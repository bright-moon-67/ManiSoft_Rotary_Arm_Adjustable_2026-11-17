"""Receding-horizon arm control with full discrete dynamics gradients."""
import json
import sys

import torch

from diffmanisoft import Simulator, State


def cost(tips_mm, actions, target, previous):
    error = (tips_mm - target).square().sum(-1)
    changes = torch.diff(actions, dim=0, prepend=previous.expand_as(actions[0])[None])
    slew = changes.square().sum((-1, -2)).mean(0)
    return error.mean(0) + error[-1] + 2 * slew


def differentiate(sim, state, actions, target, previous):
    # Checkpoint at control boundaries. Recompute just one 250-substep graph
    # at a time, passing all state adjoints back through every boundary.
    states = [state]
    with torch.no_grad():
        for action in actions:
            states.append(sim.step(states[-1], action))
    tips = torch.stack([s.tip_position for s in states[1:]]) * 1000
    tips.requires_grad_()
    controls = actions.detach().requires_grad_()
    loss = cost(tips, controls, target, previous).sum()
    tip_grad, gradient = torch.autograd.grad(loss, (tips, controls))
    adjoint = [torch.zeros_like(v) for v in states[-1][:-1]]
    for i in reversed(range(len(actions))):
        values = [v.detach().requires_grad_() for v in states[i][:-1]]
        current = State(*values, states[i].time_s)
        action = actions[i].detach().requires_grad_()
        following = sim.step(current, action)
        adjoint[0][:, -1] += 1000 * tip_grad[i]
        derivatives = torch.autograd.grad(following[:-1], (*values, action), adjoint)
        adjoint = list(derivatives[:-1])
        gradient[i] += derivatives[-1]
    if not torch.isfinite(gradient).all():
        raise FloatingPointError("Nonfinite MPC derivative")
    return gradient


class Controller:
    def __init__(self, target, horizon):
        self.sim = Simulator()
        self.target = self.sim.tensor(target)
        self.previous = self.sim.reset().activation
        self.plan = self.previous[None].repeat(horizon, 1, 1, 1)
        # Separate common extension from differential bending. Include the
        # unmodified warm start so the line search can reject a bad step.
        self.scales = self.sim.tensor([(0, 0), (.04, 0), (.12, 0), (.3, 0),
                                       (0, .25), (0, .55), (.04, .2), (.12, .35),
                                       (.3, .45), (.55, .5), (.015, .06)])
        self.batch = Simulator(batch_size=len(self.scales))

    def solve(self, state, iterations):
        plan = self.plan
        expanded = State(*(v.expand(len(self.scales), *v.shape[1:]) for v in state))
        for _ in range(iterations):
            grad = differentiate(self.sim, state, plan, self.target, self.previous)
            mean = grad.mean(-1, keepdim=True)
            bend = grad - mean
            extension = mean / mean.abs().max().clamp_min(1e-12)
            bend = bend / bend.abs().max().clamp_min(1e-12)
            scales = self.scales[None, :, :, None, None]
            candidates = (plan - scales[:, :, 0] * extension - scales[:, :, 1] * bend).clamp(0, 1)
            with torch.no_grad():
                tips = self.batch.rollout(expanded, candidates).tip_position * 1000
                scores = cost(tips, candidates, self.target, self.previous)
                if not torch.isfinite(scores).all():
                    raise FloatingPointError("Nonfinite MPC prediction")
                index = scores.argmin().item()
                plan = candidates[:, index:index + 1]
                if index == 0:
                    break
        self.previous = plan[0]
        self.plan = torch.cat((plan[1:], plan[-1:]))
        return dict(command=self.previous[0].tolist(), prediction=tips[:, index].tolist(),
                    gradient=grad.norm().item(), loss=scores[index].item())


if __name__ == "__main__":
    torch.set_num_threads(1)
    options = json.loads(sys.stdin.readline())
    controller = Controller(options["target"], options["horizon"])
    for line in sys.stdin:
        feedback = json.loads(line)
        state = State(*(controller.sim.tensor(feedback[key])[None] for key in State._fields))
        result = controller.solve(state, options["iterations"])
        print(json.dumps(result, allow_nan=False), flush=True)
