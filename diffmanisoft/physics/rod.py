"""Discrete Cosserat balance laws for equal undeformed element lengths."""
import torch
from torch.nn.functional import pad

from .rotations import log_map


def difference(values):
    return pad(values, (0, 0, 0, 1)) - pad(values, (0, 0, 1, 0))


def matvec(matrix, vector):
    return (matrix @ vector.unsqueeze(-1)).squeeze(-1)


def loads(position, directors, velocity, omega, rest_sigma, rest_kappa,
          length, shear, bend, inertia, axis):
    edges = position[:, 1:] - position[:, :-1]
    lengths = torch.linalg.vector_norm(edges, dim=-1, keepdim=True)
    stretch = lengths / length
    tangent = matvec(directors, edges / lengths)
    sigma = stretch * tangent - axis
    stress = shear * (sigma - rest_sigma)
    forces = difference(matvec(directors.transpose(-1, -2), stress) / stretch)

    relative = directors[:, 1:] @ directors[:, :-1].transpose(-1, -2)
    kappa = -log_map(relative) / length
    torques = elastic_torques(kappa, rest_kappa, stretch, bend, length, tangent, stress)
    momentum = inertia * omega / stretch
    delta_v = velocity[:, 1:] - velocity[:, :-1]
    stretch_rate = (edges * delta_v).sum(-1, keepdim=True) / (lengths * length)
    torques = torques + torch.cross(momentum, omega, dim=-1) + momentum * stretch_rate / stretch
    return forces, torques, stretch


def elastic_torques(kappa, rest_kappa, stretch, bend, length, tangent, stress):
    joint_stretch = 0.5 * (stretch[:, 1:] + stretch[:, :-1])
    couple = bend * (kappa - rest_kappa) / joint_stretch.pow(3)
    moment = torch.cross(kappa, couple, dim=-1) * (0.5 * length)
    torques = difference(couple) + pad(moment, (0, 0, 1, 0)) + pad(moment, (0, 0, 0, 1))
    return torques + torch.cross(tangent, stress, dim=-1) * length
