"""Exercise the fixed-base RL and functional interfaces with identical episodes."""
from pathlib import Path
import sys

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from diffmanisoft import DiffManiSoftEnv
from diffmanisoft.learning import Policy


def check_tasks():
    policy = Policy().double()
    for sections, task in [(2, "reach"), (3, "tracking"), (4, "moving_target")]:
        env = DiffManiSoftEnv(num_envs=2, num_segments=sections, task=task, horizon=2)
        obs = env.reset()
        assert obs.shape == (2, env.obs_dim)
        for index in range(2):
            action = policy(obs).sigmoid()
            assert action.shape == (2, 4 * sections)
            obs, reward, done, info = env.step(action)
            assert not obs.requires_grad and not reward.requires_grad
            assert bool(done.all()) == (index == 1)
            assert torch.isfinite(info["error_mm"]).all()
            torch.testing.assert_close(env.state.arm.position[:, 0], env.sim.root.expand(2, 3))
            torch.testing.assert_close(env.state.arm.directors[:, 0], env.sim.neutral.expand(2, 3, 3))
        try:
            env.step(action)
        except RuntimeError:
            pass
        else:
            raise AssertionError("Expected reset after termination")
        print(task, sections, "OK", flush=True)


def check_randomization():
    ranges = dict(youngs_modulus_pa=[1.95e6, 2e6], section_mass_kg=[.49, .51],
                  section_bending_scales=[.024, .026], damping=[6.9, 7.1],
                  chamber_time_constant_s=[.099, .101], max_length_ratio=[1.48, 1.5],
                  drive_gain=[.95, 1.05], noise_std_m=[0, .0002],
                  delay_steps=[1, 1], payload_kg=[.001, .005])
    env = DiffManiSoftEnv(num_envs=2, task="robust", horizon=2,
                          randomization=ranges, checkpoint_steps=25)
    path = [[0., 0., -.42], [.005, 0., -.425]]
    initial = env.reset(seed=17, trajectory=path)
    torch.testing.assert_close(initial, env.reset(seed=17, trajectory=path))
    actions = torch.full((2, 2, 12), .17, dtype=torch.float64, requires_grad=True)
    state = env.state
    params = dict(env.parameters)
    payload = params["payload_kg"].requires_grad_()
    for i, action in enumerate(actions):
        state, obs, reward = env.transition(state, action, params)
        assert env.state.step == i
        observed, score, _, info = env.step(action)
        torch.testing.assert_close(obs, observed)
        torch.testing.assert_close(reward, score)
        torch.testing.assert_close(info["target_m"], env.sim.tensor(path[i]).expand(2, 3))
    gradient, mass_grad = torch.autograd.grad(reward.sum(), (actions, payload))
    assert torch.isfinite(gradient).all() and gradient[0].norm() > 0 and gradient[1].norm() == 0
    assert torch.isfinite(mass_grad).all() and mass_grad.norm() > 0
    print("Seed, delayed action, noise, payload, trajectory and gradients OK")


if __name__ == "__main__":
    torch.set_num_threads(1)
    torch.manual_seed(42)
    check_tasks()
    check_randomization()
