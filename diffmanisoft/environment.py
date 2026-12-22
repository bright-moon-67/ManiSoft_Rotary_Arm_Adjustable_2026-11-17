"""Batched fixed-base control tasks. Public positions are in metres."""
import math
from typing import NamedTuple

import torch

from .simulator import Simulator, State


class Episode(NamedTuple):
    arm: State
    step: int
    targets: torch.Tensor
    history: torch.Tensor
    noise: torch.Tensor
    bias: torch.Tensor = None
    drift: torch.Tensor = None
    velocity_noise: torch.Tensor = None
    filter_state: torch.Tensor = None
    filtered_velocity: torch.Tensor = None
    delay_schedule: torch.Tensor = None


TRACKING_PATHS = ("circle", "line", "sine", "variable_speed")


class DiffManiSoftEnv:
    tasks = ("reach", "random_reach", "tracking", "moving_target", "robust",
             "target_switch", "deformed_reach")

    def __init__(self, num_envs=1, num_segments=3, backend="cosserat", device="cpu",
                 dtype=torch.float64, horizon=8, task="reach", target=None,
                 randomization=None, checkpoint_steps=None, seed=0, tracking_path="circle",
                 speed_m_s=None, path_length_m=None, sine_amplitude_m=0.005,
                 initial_deformation=0.0, initial_deformation_substeps=20,
                 switch_step=None, switch_target=None, velocity_source="true",
                 activation_source="sim"):
        if backend != "cosserat" or task not in self.tasks or horizon < 1:
            raise ValueError("Invalid backend, task or horizon")
        if tracking_path not in TRACKING_PATHS:
            raise ValueError(f"Unknown tracking path {tracking_path}")
        if velocity_source not in ("true", "filtered") or activation_source not in ("sim", "action"):
            raise ValueError("Invalid observation source")
        if initial_deformation < 0 or initial_deformation_substeps < 1:
            raise ValueError("Invalid initial deformation settings")
        self.sim = Simulator(device, dtype, num_envs, num_segments)
        self.num_envs = num_envs
        self.action_dim = 4 * num_segments
        self.obs_dim = 10 + self.action_dim
        self.horizon = horizon
        self.task = task
        self.checkpoint_steps = checkpoint_steps
        self.ranges = dict(randomization or {})
        if task == "robust" and not self.ranges:
            raise ValueError("Supply explicit randomization ranges for robust control")
        self.tracking_path = tracking_path
        self.speed_m_s = speed_m_s
        self.path_length_m = path_length_m
        if (speed_m_s is not None and path_length_m is not None
                and tracking_path in ("circle", "line", "variable_speed")):
            duration = horizon * self.sim.arm["control_dt_s"]
            if abs(speed_m_s * duration - path_length_m) > 1e-9:
                raise ValueError("speed_m_s * horizon * control_dt_s must equal path_length_m")
        self.sine_amplitude_m = sine_amplitude_m
        self.initial_deformation = initial_deformation
        self.initial_deformation_substeps = initial_deformation_substeps
        self.switch_step = max(1, horizon // 2) if switch_step is None else switch_step
        if task == "target_switch" and not 1 <= self.switch_step < horizon:
            raise ValueError("switch_step must fall inside the episode")
        self.switch_target = None if switch_target is None else self.sim.tensor(switch_target)
        self.velocity_source = velocity_source
        self.activation_source = activation_source
        self.generator = torch.Generator(device=self.sim.device).manual_seed(seed)
        rest = self.sim.reset().tip_position[0]
        self.goal = rest + self.sim.tensor([.008, -.004, -.0195]) if target is None else self.sim.tensor(target)
        if self.goal.shape != (3,) or not torch.isfinite(self.goal).all():
            raise ValueError("target must be a finite XYZ vector in metres")
        self.state = None

    def _uniform(self, shape):
        return torch.rand(shape, generator=self.generator, device=self.sim.device, dtype=self.sim.dtype)

    def _parameters(self):
        scalar = {"youngs_modulus_pa", "section_mass_kg", "damping", "chamber_time_constant_s",
                  "max_length_ratio", "payload_kg", "noise_std_m", "delay_steps",
                  "noise_bias_std_m", "noise_drift_std_m", "velocity_noise_std_m_s",
                  "delay_jitter_steps"}
        widths = {"section_bending_scales": self.sim.sections, "drive_gain": self.action_dim,
                  "section_stiffness_factors": self.sim.sections}
        params = {}
        for name, (low, high) in self.ranges.items():
            if name not in scalar and name not in widths:
                raise ValueError(f"Unknown parameter {name}")
            if not (math.isfinite(high) and 0 <= low <= high):
                raise ValueError(f"Invalid range for {name}")
            if name in ("delay_steps", "delay_jitter_steps"):
                if int(low) != low or int(high) != high:
                    raise ValueError(f"{name} must be an integer range")
                if high > self.horizon:
                    raise ValueError(f"{name} must be an integer within the episode")
                params[name] = torch.randint(int(low), int(high) + 1, (self.num_envs,),
                                             generator=self.generator, device=self.sim.device)
            else:
                shape = (self.num_envs, widths[name]) if name in widths else (self.num_envs,)
                params[name] = low + (high - low) * self._uniform(shape)
        return params

    def _tracking_targets(self, goals, shape):
        dt = self.sim.arm["control_dt_s"]
        duration = self.horizon * dt
        t = torch.arange(1, self.horizon + 1, device=self.sim.device,
                         dtype=self.sim.dtype)[:, None]
        if self.tracking_path == "circle" and self.speed_m_s is None and self.path_length_m is None:
            # Preserve the original 5 mm circle trajectory.
            phase = 2 * math.pi * t / self.horizon
            return goals + .005 * torch.stack((phase.cos(), phase.sin(), torch.zeros_like(t)), -1)
        length = self.path_length_m if self.path_length_m is not None else (
            self.speed_m_s * duration if self.speed_m_s is not None else .03)
        speed = self.speed_m_s if self.speed_m_s is not None else length / duration
        if self.tracking_path == "circle":
            radius = speed * duration / (2 * math.pi)
            phase = speed * t * dt / radius
            offset = radius * torch.stack((phase.cos(), phase.sin(), torch.zeros_like(t)), -1)
        elif self.tracking_path == "line":
            x = -length / 2 + speed * t * dt
            offset = torch.stack((x, torch.zeros_like(x), torch.zeros_like(x)), -1)
        elif self.tracking_path == "sine":
            x = -length / 2 + speed * t * dt
            y = self.sine_amplitude_m * torch.sin(2 * math.pi * (x + length / 2) / max(length, 1e-9))
            offset = torch.stack((x, y, torch.zeros_like(x)), -1)
        else:
            fraction = t * dt / duration
            x = -length / 2 + speed * duration * (
                fraction + .75 * (1 - torch.cos(2 * math.pi * fraction)) / (2 * math.pi))
            offset = torch.stack((x, torch.zeros_like(x), torch.zeros_like(x)), -1)
        return goals + offset

    def _targets(self, trajectory):
        shape = (self.horizon, self.num_envs, 3)
        if trajectory is not None:
            path = self.sim.tensor(trajectory)
            if path.shape == (self.horizon, 3):
                path = path[:, None]
            if path.shape not in ((self.horizon, 1, 3), shape) or not torch.isfinite(path).all():
                raise ValueError("Expected finite [horizon, (batch), 3] targets")
            return path.expand(shape)
        goals = self.goal.expand(shape)
        if self.task in ("random_reach", "deformed_reach", "target_switch"):
            first = goals + (self._uniform((self.num_envs, 3)) - .5) * .016
            if self.task != "target_switch":
                return first
            if self.switch_target is None:
                second = 2 * goals - first
            else:
                if self.switch_target.shape != (3,) or not torch.isfinite(self.switch_target).all():
                    raise ValueError("switch_target must be a finite XYZ vector in metres")
                second = self.switch_target.expand(self.num_envs, 3)
            steps = torch.arange(self.horizon, device=self.sim.device)[:, None, None]
            return torch.where(steps >= self.switch_step,
                               second.expand(shape), first.expand(shape))
        t = torch.arange(1, self.horizon + 1, device=self.sim.device, dtype=self.sim.dtype)[:, None]
        if self.task == "tracking":
            return self._tracking_targets(goals, shape)
        if self.task == "moving_target":
            velocity = (self._uniform((self.num_envs, 3)) - .5) * .04
            return goals + t[..., None] * self.sim.arm["control_dt_s"] * velocity
        return goals

    def _deform(self, arm):
        if self.initial_deformation <= 0:
            return arm
        activation = self._uniform((self.num_envs, self.sim.sections, 4)) * self.initial_deformation
        with torch.no_grad():
            deformed = arm._replace(activation=activation)
            material = self.sim._material(self.parameters)
            deformed = self.sim._integrate(deformed, activation, material,
                                           self.initial_deformation_substeps)
        return deformed

    def reset(self, *, seed=None, trajectory=None):
        if seed is not None:
            self.generator.manual_seed(seed)
        self.parameters = self._parameters()
        goals = self._targets(trajectory)
        delay_max = int(self.ranges.get("delay_steps", (0, 0))[1])
        jitter_max = int(self.ranges.get("delay_jitter_steps", (0, 0))[1])
        history = goals.new_zeros(self.num_envs, 1 + delay_max + jitter_max, self.action_dim)
        noise = goals.new_zeros(self.horizon + 1, self.num_envs, 3)
        if "noise_std_m" in self.parameters:
            noise.normal_(generator=self.generator)
            noise *= self.parameters["noise_std_m"][:, None]
        bias = goals.new_zeros(self.num_envs, 3)
        if "noise_bias_std_m" in self.parameters:
            bias.normal_(generator=self.generator)
            bias *= self.parameters["noise_bias_std_m"][:, None]
        drift = goals.new_zeros(self.num_envs, 3)
        if "noise_drift_std_m" in self.parameters:
            drift.normal_(generator=self.generator)
            drift *= self.parameters["noise_drift_std_m"][:, None]
        velocity_noise = None
        if "velocity_noise_std_m_s" in self.parameters:
            velocity_noise = goals.new_zeros(self.horizon + 1, self.num_envs, 3)
            velocity_noise.normal_(generator=self.generator)
            velocity_noise *= self.parameters["velocity_noise_std_m_s"][:, None]
        delay_schedule = None
        if jitter_max > 0:
            delay_schedule = torch.randint(0, jitter_max + 1, (self.horizon, self.num_envs),
                                           generator=self.generator, device=self.sim.device)
        arm = self._deform(self.sim.reset())
        filter_state = arm.tip_position + noise[0] + bias
        state = Episode(arm, 0, goals, history, noise, bias, drift, velocity_noise,
                        filter_state, goals.new_zeros(self.num_envs, 3), delay_schedule)
        self.state = state
        return self.observe(state)

    def _delayed_command(self, state, params, step, command):
        rows = torch.arange(self.num_envs, device=self.sim.device)
        delay = params.get("delay_steps")
        if delay is None:
            delay = torch.zeros(self.num_envs, dtype=torch.long, device=self.sim.device)
        if state.delay_schedule is not None:
            delay = delay + state.delay_schedule[min(step, self.horizon - 1)]
        delay = delay.clamp(max=state.history.shape[1] - 1)
        return state.history[rows, delay]

    def observe(self, state):
        goal = state.targets[min(state.step, self.horizon - 1)]
        tip = state.arm.tip_position + state.noise[state.step]
        if state.bias is not None:
            tip = tip + state.bias + state.drift * state.step
        progress = tip.new_full((self.num_envs, 1), state.step / self.horizon)
        if self.velocity_source == "filtered":
            velocity = state.filtered_velocity
        else:
            velocity = state.arm.velocity[:, -1]
            if state.velocity_noise is not None:
                velocity = velocity + state.velocity_noise[state.step]
        if self.activation_source == "sim":
            activation = state.arm.activation.flatten(1)
        else:
            activation = state.history[:, 0]
        return torch.cat(((goal - tip) * 50, (tip - self.sim.root) * 2,
                          velocity, progress, activation), dim=1)

    def transition(self, state, action, parameters=None):
        if state.step >= self.horizon:
            raise RuntimeError("Episode finished. Call reset()")
        params = self.parameters if parameters is None else parameters
        command = self.sim._command(action).flatten(1)
        history = torch.cat((command[:, None], state.history[:, :-1]), dim=1)
        old_state = state._replace(history=history)
        applied = self._delayed_command(old_state, params, state.step, command)
        if "drive_gain" in params:
            applied = (applied * params["drive_gain"]).clamp(0, 1)
        arm = self.sim.step(state.arm, applied, params, checkpoint_steps=self.checkpoint_steps)
        step = state.step + 1
        measurement = arm.tip_position + state.noise[step]
        if state.bias is not None:
            measurement = measurement + state.bias + state.drift * step
        if self.velocity_source == "filtered":
            filtered = state.filter_state + .5 * (measurement - state.filter_state)
            filtered_velocity = (filtered - state.filter_state) / self.sim.arm["control_dt_s"]
        else:
            filtered = state.filter_state
            filtered_velocity = state.filtered_velocity
        following = Episode(arm, step, state.targets, history, state.noise, state.bias,
                            state.drift, state.velocity_noise, filtered, filtered_velocity,
                            state.delay_schedule)
        error = (arm.tip_position - state.targets[state.step]) * 50
        reward = -error.square().sum(-1) - .001 * applied.square().mean(-1)
        return following, self.observe(following), reward

    @torch.no_grad()
    def step(self, action):
        if self.state is None:
            raise RuntimeError("Call reset() before step()")
        self.state, obs, reward = self.transition(self.state, action)
        goal = self.state.targets[self.state.step - 1]
        error = (self.state.arm.tip_position - goal).norm(dim=-1) * 1000
        done = torch.full_like(reward, self.state.step == self.horizon, dtype=torch.bool)
        return obs, reward, done, {"error_mm": error, "target_m": goal, "tip_m": self.state.arm.tip_position}
