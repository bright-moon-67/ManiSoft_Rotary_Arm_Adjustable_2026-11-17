"""Batched fixed-base Position Verlet solver, SI units."""
import json
import math
from pathlib import Path
from typing import NamedTuple

import torch
from torch.utils.checkpoint import checkpoint

from .physics import actuator
from .physics.rod import loads
from .physics.rotations import exp_map

try:
    from torch.profiler import record_function as _record_function
except ImportError:  # pragma: no cover - older PyTorch without profiler
    _record_function = None

_annotations = False


class _NullMarkers:
    __slots__ = ()

    def __enter__(self):
        return None

    def __exit__(self, *exc):
        return False


_NULL = _NullMarkers()


def set_annotations(enabled):
    """Enable profiler markers in physics loops; off by default to avoid overhead."""
    global _annotations
    _annotations = bool(enabled)


def _mark(name):
    return _record_function(name) if _annotations and _record_function is not None else _NULL


class State(NamedTuple):
    position: torch.Tensor
    directors: torch.Tensor
    velocity: torch.Tensor
    omega: torch.Tensor
    activation: torch.Tensor
    time_s: torch.Tensor

    @property
    def tip_position(self):
        return self.position[..., -1, :]


class Simulator:
    def __init__(self, device="cpu", dtype=torch.float64, batch_size=1,
                 num_segments=None, config=None):
        if config is None:
            path = Path(__file__).resolve().parents[1] / "arm_config.json"
            config = json.loads(path.read_text(encoding="utf-8"))
        # Saved ArmConfig snapshots flatten arm fields beside the fixed base.
        arm = config.get("arm", config)
        self.arm = arm
        self.batch = batch_size
        self.sections = arm["section_count"] if num_segments is None else num_segments
        if self.sections not in (2, 3, 4) or batch_size < 1:
            raise ValueError("Expected 2–4 sections and a positive batch size")
        self.dtype = getattr(torch, dtype) if isinstance(dtype, str) else dtype
        self.device = torch.device(device)
        self.elements = arm["elements_per_segment"]
        self.count = self.sections * self.elements
        self.length = arm["segment_length_m"] / self.elements
        self.dt = arm["physics_dt_s"]
        self.substeps = round(arm["control_dt_s"] / self.dt)
        if self.substeps < 1 or abs(self.substeps * self.dt - arm["control_dt_s"]) > 1e-12:
            raise ValueError("Control interval must contain whole physics steps")
        base = config["gimbal"]
        self.root = self.tensor(base["pivot_m"]) + self.tensor(base["flange_offset_m"])
        self.neutral = self.tensor([1, -1, -1]).diag()
        self.axis = self.tensor([0, 0, 1])
        self.gravity = self.tensor([0, 0, -9.80665])
        self.area = arm["width_m"] * arm["depth_m"]
        self.fit = actuator.fiber_fit(arm["width_m"], arm["depth_m"],
                                      arm["top_view_up_is_rear"], self.tensor)
        self.weights = self.tensor([0.5] + [1] * (self.count - 1) + [0.5])[:, None]

    def tensor(self, value):
        return torch.as_tensor(value, device=self.device, dtype=self.dtype)

    def reset(self):
        distance = self.tensor(list(range(self.count + 1)))[:, None] * self.length
        position = (self.root - distance * self.axis).expand(self.batch, -1, -1).clone()
        directors = self.neutral.expand(self.batch, self.count, 3, 3).clone()
        return State(position, directors, torch.zeros_like(position),
                     torch.zeros_like(position[:, :-1]),
                     position.new_zeros(self.batch, self.sections, 4), position.new_zeros(self.batch))

    def _material(self, parameters):
        def scalar(name):
            value = parameters.get(name, self.arm.get(name))
            if name == "section_mass_kg" and value is None:
                value = self.arm["density_kg_m3"] * self.area * self.arm["segment_length_m"]
            value = self.tensor(value)
            if name == "poisson_ratio":
                valid = (value > -1) & (value <= 0.5)
            elif name == "max_length_ratio":
                valid = value >= 1
            else:
                valid = value > 0
            if not (torch.isfinite(value) & valid).all():
                raise ValueError(f"Invalid {name}")
            return value.reshape(-1, 1, 1).expand(self.batch, 1, 1)

        young = scalar("youngs_modulus_pa")
        shear_modulus = young / (2 * (1 + scalar("poisson_ratio")))
        mass = scalar("section_mass_kg") / self.elements
        damping = scalar("damping")
        moment = self.area ** 2 / (4 * math.pi)
        inertia = mass * (moment / self.area) * self.tensor([1, 1, 2])
        transverse = 27 / 28 * shear_modulus
        shear = self.area * torch.cat((transverse, transverse, young), -1)
        scales = list(self.arm.get("section_bending_scales") or [1.0])
        scales = (scales + [scales[-1]] * self.sections)[:self.sections]
        factors = self.tensor(parameters.get("section_bending_scales", scales))
        if "section_stiffness_factors" in parameters:
            factors = factors * self.tensor(parameters["section_stiffness_factors"])
        if not (torch.isfinite(factors) & (factors > 0)).all():
            raise ValueError("Bending scales must be finite and positive")
        factors = factors.expand(self.batch, self.sections).repeat_interleave(self.elements, dim=1)
        joint = 2 / (1 / factors[:, :-1] + 1 / factors[:, 1:])
        bending = young * joint[..., None]
        twisting = (2 * shear_modulus).expand_as(bending)
        bend = moment * torch.cat((bending, bending, twisting), -1)
        gain = -torch.expm1(-self.dt / scalar("chamber_time_constant_s"))
        nodal_mass = mass * self.weights
        if "payload_kg" in parameters:
            payload = self.tensor(parameters["payload_kg"]).reshape(-1, 1, 1)
            if not (torch.isfinite(payload) & (payload >= 0)).all():
                raise ValueError("Invalid payload_kg")
            # A point mass at the final node shares its acceleration and gravity.
            nodal_mass = torch.cat((nodal_mass[:, :-1], nodal_mass[:, -1:] + payload), dim=1)
        return (gain, scalar("max_length_ratio"), shear, bend, inertia,
                nodal_mass, torch.exp(-damping * self.dt),
                torch.exp(-damping * self.dt * mass / inertia))

    def _drift(self, position, directors, velocity, omega):
        half = 0.5 * self.dt
        moved = position[:, 1:] + half * velocity[:, 1:]
        rotated = exp_map(-half * omega[:, 1:]) @ directors[:, 1:]
        return (torch.cat((self.root.expand(self.batch, 1, 3), moved), 1),
                torch.cat((self.neutral.expand(self.batch, 1, 3, 3), rotated), 1))

    def _integrate(self, state, action, material, steps):
        if _annotations:
            return self._integrate_annotated(state, action, material, steps)
        gain, ratio, shear, bend, inertia, mass, linear, angular = material
        position, directors, velocity, omega, activation, time = state
        for _ in range(steps):
            activation, sigma, kappa = actuator.update(
                activation, action, gain, ratio, self.fit, self.elements)
            position, directors = self._drift(position, directors, velocity, omega)
            force, torque, stretch = loads(
                position, directors, velocity, omega, sigma, kappa,
                self.length, shear, bend, inertia, self.axis)
            velocity = (velocity + self.dt * (force / mass + self.gravity)) * linear
            omega = (omega + self.dt * torque * stretch / inertia) * angular.pow(stretch)
            velocity = torch.cat((torch.zeros_like(velocity[:, :1]), velocity[:, 1:]), 1)
            omega = torch.cat((torch.zeros_like(omega[:, :1]), omega[:, 1:]), 1)
            position, directors = self._drift(position, directors, velocity, omega)
        return State(position, directors, velocity, omega, activation, time + steps * self.dt)

    def _integrate_annotated(self, state, action, material, steps):
        gain, ratio, shear, bend, inertia, mass, linear, angular = material
        position, directors, velocity, omega, activation, time = state
        with _mark("physics_substeps"):
            for _ in range(steps):
                with _mark("actuator"):
                    activation, sigma, kappa = actuator.update(
                        activation, action, gain, ratio, self.fit, self.elements)
                with _mark("drift"):
                    position, directors = self._drift(position, directors, velocity, omega)
                with _mark("internal_force_torque"):
                    force, torque, stretch = loads(
                        position, directors, velocity, omega, sigma, kappa,
                        self.length, shear, bend, inertia, self.axis)
                with _mark("integration_boundary"):
                    velocity = (velocity + self.dt * (force / mass + self.gravity)) * linear
                    omega = (omega + self.dt * torque * stretch / inertia) * angular.pow(stretch)
                    velocity = torch.cat((torch.zeros_like(velocity[:, :1]), velocity[:, 1:]), 1)
                    omega = torch.cat((torch.zeros_like(omega[:, :1]), omega[:, 1:]), 1)
                    position, directors = self._drift(position, directors, velocity, omega)
        return State(position, directors, velocity, omega, activation, time + steps * self.dt)

    def _command(self, action):
        action = self.tensor(action)
        if action.shape == (self.batch, self.sections * 4):
            action = action.reshape(self.batch, self.sections, 4)
        if action.shape != (self.batch, self.sections, 4):
            raise ValueError("Expected [batch, sections, 4] or [batch, 4 * sections]")
        if not ((action >= 0) & (action <= 1)).all():
            raise ValueError("Commands must be in [0, 1]")
        return action

    def step(self, state, action, parameters=None, *, substeps=None, checkpoint_steps=None):
        action = self._command(action)
        steps = self.substeps if substeps is None else substeps
        if not 1 <= steps <= self.substeps:
            raise ValueError("Invalid number of physics steps")
        return self._advance(state, action, self._material(parameters or {}), steps, checkpoint_steps)

    def _advance(self, state, action, material, steps, checkpoint_steps):
        if checkpoint_steps is not None and (type(checkpoint_steps) is not int or checkpoint_steps < 1):
            raise ValueError("checkpoint_steps must be a positive integer")
        if _annotations:
            with _mark("control_cycle"):
                return self._advance_body(state, action, material, steps, checkpoint_steps)
        return self._advance_body(state, action, material, steps, checkpoint_steps)

    def _advance_body(self, state, action, material, steps, checkpoint_steps):
        if checkpoint_steps is None or not torch.is_grad_enabled():
            return self._integrate(state, action, material, steps)
        start = state.time_s
        for offset in range(0, steps, checkpoint_steps):
            count = min(checkpoint_steps, steps - offset)
            state = checkpoint(self._integrate, state, action, material, count,
                               use_reentrant=False, preserve_rng_state=False)
        return state._replace(time_s=start + steps * self.dt)

    def rollout(self, initial_state, actions, parameters=None, *, checkpoint_steps=None,
                truncate_every=None):
        """Stack successive control endpoints along the leading time dimension."""
        if truncate_every is not None and (type(truncate_every) is not int or truncate_every < 1):
            raise ValueError("truncate_every must be a positive control interval count")
        state = initial_state
        states = []
        material = self._material(parameters or {})
        for index, action in enumerate(actions):
            if truncate_every and index and index % truncate_every == 0:
                # Truncated BPTT deliberately drops dependence on earlier intervals.
                state = State(*(value.detach() for value in state))
            action = self._command(action)
            state = self._advance(state, action, material, self.substeps, checkpoint_steps)
            states.append(state)
        if not states:
            raise ValueError("Expected at least one action")
        return State(*(torch.stack(values) for values in zip(*states)))

    @torch.inference_mode()
    def infer(self, initial_state, actions, parameters=None):
        """Run a rollout without saving an autograd graph."""
        return self.rollout(initial_state, actions, parameters)
