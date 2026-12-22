"""SO(3) operations for world-to-material directors."""
import torch


def exp_map(vector):
    x, y, z = vector.unbind(-1)
    zero = torch.zeros_like(x)
    skew = torch.stack((zero, -z, y, z, zero, -x, -y, x, zero), -1)
    skew = skew.reshape(*vector.shape[:-1], 3, 3)
    squared = vector.square().sum(-1)[..., None, None]
    angle = squared.clamp_min(1e-6).sqrt()
    small = squared < 1e-6
    first = torch.where(small, 1 - squared / 6 + squared.square() / 120,
                        angle.sin() / angle)
    second = torch.where(small, 0.5 - squared / 24 + squared.square() / 720,
                         2 * ((angle * 0.5).sin() / angle).square())
    identity = torch.eye(3, device=vector.device, dtype=vector.dtype)
    return identity + first * skew + second * (skew @ skew)


def log_map(rotation):
    """Principal rotation vector for neighboring elements (angle below pi)."""
    skew = (rotation - rotation.transpose(-1, -2)) * 0.5
    vector = torch.stack((skew[..., 2, 1], skew[..., 0, 2], skew[..., 1, 0]), -1)
    cosine = (rotation.diagonal(dim1=-2, dim2=-1).sum(-1, keepdim=True) - 1) * 0.5
    squared = vector.square().sum(-1, keepdim=True)
    sine = squared.clamp_min(torch.finfo(rotation.dtype).tiny).sqrt()
    factor = torch.where((squared < 1e-6) & (cosine > 0),
                         1 + squared / 6 + 3 * squared.square() / 40,
                         torch.atan2(sine, cosine) / sine)
    return vector * factor
