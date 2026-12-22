"""Constant commands from implicit differentiation of static rod equilibrium."""
import torch

from ..physics import actuator
from ..physics.rod import elastic_torques, matvec
from ..physics.rotations import exp_map


class StaticArm:
    def __init__(self, sim):
        self.sim = sim
        _, self.ratio, self.shear, self.bend, _, mass, _, _ = sim._material({})
        # Each element supports every node distal to its proximal end.
        self.weight = mass[:, 1:].flip(1).cumsum(1).flip(1) * sim.gravity

    def balance(self, curvature, command):
        sim = self.sim
        _, sigma, natural = actuator.update(
            torch.zeros_like(command), command, 1., self.ratio, sim.fit, sim.elements)
        kappa = curvature.reshape(1, -1, 3)
        frames = [sim.neutral]
        for rotation in exp_map(-sim.length * kappa[0]).unbind():
            frames.append(rotation @ frames[-1])
        directors = torch.stack(frames)[None]
        # With p = undeformed strain + e * load / stiffness, solve e = |p|.
        offset = sim.axis + sigma
        load = matvec(directors, self.weight)
        compliance = load / self.shear
        a = 1 - compliance.square().sum(-1, keepdim=True)
        b = (offset * compliance).sum(-1, keepdim=True)
        stretch = (b + (b.square() + a * offset.square().sum(-1, keepdim=True)).sqrt()) / a
        strain = offset + stretch * compliance
        torque = elastic_torques(kappa, natural, stretch, self.bend, sim.length,
                                 strain / stretch, stretch * load)
        edges = sim.length * matvec(directors.transpose(-1, -2), strain)
        tip = sim.root + edges.sum(1)[0]
        return torque[:, 1:].flatten(), tip

    def tip_mm(self, command):
        # Solve under no history, then differentiate R(k,u)=0 via dk/du=-Rk^-1 Ru.
        fixed = command.detach()
        curvature = fixed.new_zeros(3 * (self.sim.count - 1))

        def residual(k):
            return self.balance(k, fixed)[0]

        for _ in range(12):
            error = residual(curvature)
            jacobian = torch.autograd.functional.jacobian(residual, curvature, vectorize=True)
            if error.abs().max() < 1e-10:
                break
            curvature = curvature - torch.linalg.solve(jacobian, error)
        else:
            raise RuntimeError("静力平衡求解未收敛，请尝试更靠近初始位置的目标。")
        torque, _ = self.balance(curvature, command)
        implicit = curvature - torch.linalg.solve(jacobian, torque)
        return 1000 * self.balance(implicit, command)[1]


def optimize(sim, target_mm, evaluate, report):
    """Seed the endpoint Jacobian from equilibrium, then fit secants to measured moves."""
    model = StaticArm(sim)
    target = sim.tensor(target_mm)
    command = sim.reset().activation
    jac = torch.autograd.functional.jacobian(model.tip_mm, command).reshape(3, -1)
    previous = None
    best = None
    for iteration in range(12):
        measured, hold = evaluate(command[0].tolist())
        tip = sim.tensor(measured)
        if previous is not None:
            change = (command - previous[0]).flatten()
            mismatch = tip - previous[1] - jac @ change
            jac = jac + torch.outer(mismatch, change) / change.square().sum().clamp_min(1e-12)
        previous = command, tip
        # Differentiate the local endpoint model at this exact PyElastica sample.
        variable = command.clone().requires_grad_()
        predicted = tip + jac @ (variable - command).flatten()
        loss = (predicted - target).square().sum() / 2
        gradient, = torch.autograd.grad(loss, variable)
        distance = (tip - target).norm().item()
        report(dict(iteration=iteration, error=distance, gradient=gradient.norm().item(),
                    tip=measured, hold=hold, command=command[0].tolist()))
        if best is None or hold < best["hold"]:
            best = dict(hold=hold, iteration=iteration)
        if hold < 5.0 and distance < 2.0:
            break
        base = command.flatten()
        delta = torch.zeros_like(base)
        for _ in range(250):
            slope = gradient.flatten() + jac.T @ (jac @ delta) + 4 * delta
            step = slope / (jac.square().sum() + 4)
            delta = (base + delta - step).clamp(0, 1) - base
        if delta.norm() < 1e-5:
            break
        command = (command + delta.reshape_as(command)).clamp(0, 1)
    return best["iteration"]


if __name__ == "__main__":
    import json
    import sys
    from diffmanisoft import Simulator

    def emit(record):
        print(json.dumps(record, allow_nan=False), flush=True)

    torch.set_num_threads(1)
    def evaluate(command):
        emit(dict(evaluate=command))
        return json.loads(sys.stdin.readline())

    index = optimize(Simulator(), json.loads(sys.stdin.readline()), evaluate, emit)
    emit(dict(best=index))
