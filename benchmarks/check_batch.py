"""Check heterogeneous batches and derivatives through uneven checkpoint blocks."""
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from diffmanisoft import Simulator, State
from performance import inputs


def check(sections):
    sim = Simulator(batch_size=2, num_segments=sections)
    state, actions, params = inputs(sim, 2)
    state.velocity.requires_grad_()
    actions.requires_grad_()
    for parameter in params.values():
        parameter.requires_grad_()
    variables = (state.velocity, actions, *params.values())

    def run(chunk):
        result = sim.step(state, actions[0], params, substeps=23, checkpoint_steps=chunk)
        gradient = torch.autograd.grad(result.tip_position.square().sum(), variables)
        return result, gradient

    expected, reference = run(None)
    actual, derivatives = run(10)
    for left, right in zip((*actual, *derivatives), (*expected, *reference)):
        torch.testing.assert_close(left, right, atol=1e-13, rtol=1e-10)
    single = Simulator(num_segments=sections)
    with torch.no_grad():
        for i in range(sim.batch):
            separate = State(*(value[i:i+1] for value in state))
            parameters = {key: value[i] for key, value in params.items()}
            result = single.step(separate, actions[0, i:i+1], parameters, substeps=23)
            for left, right in zip(expected, result):
                torch.testing.assert_close(left[i], right[0], atol=1e-12, rtol=1e-9)
    print(f"{sections} sections: independent states, controls, parameters and gradients OK")


def check_truncation():
    sim = Simulator()
    state, actions, params = inputs(sim, 2)
    actions.requires_grad_()
    prediction = sim.infer(state, actions, params)
    assert not prediction.tip_position.requires_grad
    for truncation in (None, 1):
        trajectory = sim.rollout(state, actions, params, checkpoint_steps=25,
                                 truncate_every=truncation)
        torch.testing.assert_close(trajectory.tip_position, prediction.tip_position)
        gradient, = torch.autograd.grad(trajectory.tip_position[-1].sum(), actions)
        assert torch.isfinite(gradient).all() and gradient[-1].norm() > 0
        assert bool(gradient[0].norm() == 0) == (truncation == 1)
    print("Two control intervals: inference, full and truncated derivatives OK")


if __name__ == "__main__":
    torch.set_num_threads(1)
    for count in (2, 3, 4):
        check(count)
    check_truncation()
