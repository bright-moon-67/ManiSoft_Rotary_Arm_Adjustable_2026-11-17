"""Extensible soft arm with a rotary clamp in the ManiSoft runtime."""

from dataclasses import dataclass
import json
from pathlib import Path

import elastica as ea
import numpy as np
from gimbal import Gimbal, GimbalConfig, GimbalPose
from physics_stepper import ElasticaSimulator


DEFAULT_CONFIG = Path(__file__).with_name("arm_config.json")
GRAVITY_M_S2 = (0.0, 0.0, -9.80665)
SECTION_COUNTS = (2, 3, 4)
CHANNELS_PER_SECTION = 4
# PyElastica material axes are [right, rear, down] at zero.
# Arm coordinates for geometry and outputs are [right, front, up].
NEUTRAL_DIRECTORS = np.diag([1.0, -1.0, -1.0])


@dataclass(frozen=True)
class ArmConfig:
    gimbal: GimbalConfig
    segment_length_m: float
    width_m: float
    depth_m: float
    top_view_up_is_rear: bool
    max_length_ratio: float
    density_kg_m3: float
    youngs_modulus_pa: float
    poisson_ratio: float
    damping: float
    elements_per_segment: int
    physics_dt_s: float
    control_dt_s: float
    chamber_time_constant_s: float
    section_bending_scales: tuple[float, ...] | None = None
    section_count: int = 3
    section_mass_kg: float | None = None

    @classmethod
    def load(cls, path=DEFAULT_CONFIG):
        with Path(path).open(encoding="utf-8") as stream:
            data = json.load(stream)
        return cls(gimbal=GimbalConfig(**data["gimbal"]), **data["arm"])

    @property
    def section_volume_m3(self):
        return self.width_m * self.depth_m * self.segment_length_m

    @property
    def drive_points_m(self):
        """Quadrant centers in arm coordinates, ordered by channels 1 to 4."""
        x = self.width_m / 4.0
        y = self.depth_m / 4.0
        if not self.top_view_up_is_rear:
            y = -y
        return np.array([[x, y], [-x, y], [-x, -y], [x, -y]])


@dataclass(frozen=True)
class ArmState:
    time_s: float
    nodes_m: np.ndarray
    element_rotations: np.ndarray
    flange_rotation: np.ndarray
    flange_velocity_m_s: np.ndarray
    flange_omega_rad_s: np.ndarray
    tip_position_m: np.ndarray
    tip_rotation: np.ndarray
    tip_velocity_m_s: np.ndarray
    tip_omega_rad_s: np.ndarray
    section_lengths_m: np.ndarray
    gimbal: GimbalPose
    chamber_activation: np.ndarray
    youngs_modulus_pa: float
    section_bending_scales: np.ndarray
    section_mass_kg: float
    max_length_ratio: float


class RotatingClamp(ea.OneEndFixedBC):
    def __init__(self, fixed_position, fixed_directors, *, gimbal, **kwargs):
        super().__init__(fixed_position, fixed_directors, **kwargs)
        self.gimbal = gimbal

    def constrain_values(self, system, time):
        pose = self.gimbal.pose_at(time)
        system.position_collection[:, 0] = pose.position_m
        system.director_collection[:, :, 0] = NEUTRAL_DIRECTORS @ pose.rotation.T

    def constrain_rates(self, system, time):
        pose = self.gimbal.pose_at(time)
        system.velocity_collection[:, 0] = pose.velocity_m_s
        director = NEUTRAL_DIRECTORS @ pose.rotation.T
        system.omega_collection[:, 0] = director @ pose.omega_rad_s


def arm_command(value, section_count=3):
    shape = (section_count, CHANNELS_PER_SECTION)
    size = section_count * CHANNELS_PER_SECTION
    command = np.asarray(value, dtype=float)
    if command.shape == (size,):
        command = command.reshape(shape)
    if command.shape != shape or not np.isfinite(command).all():
        raise ValueError(f"Expected {size} finite arm commands, flat or in a {shape} array")
    if np.any(command < 0.0) or np.any(command > 1.0):
        raise ValueError("Normalized arm commands must be in [0, 1]")
    return command


def bending_scale_command(value, section_count=3):
    scales = np.asarray(value, dtype=float)
    if scales.shape != (section_count,) or not np.all(np.isfinite(scales) & (scales > 0)):
        raise ValueError(f"Expected {section_count} finite positive section bending scales")
    return scales


class ExtensibleArm:
    """step(u, gimbal_angles_deg) advances one control interval.

    u has four channels per section in top-to-bottom order, flat or 2D.
    The optional physical output angles are [yaw, swing, spin] in degrees.
    They are reached at the end of the step. Omit them to hold the last pose.
    """

    def __init__(self, config=None):
        self.config = config if config is not None else ArmConfig.load()
        config = self.config
        if type(config.section_count) is not int or config.section_count not in SECTION_COUNTS:
            raise ValueError("The arm must have two, three or four sections")
        self.command_shape = (config.section_count, CHANNELS_PER_SECTION)
        positive = (
            config.segment_length_m, config.width_m, config.depth_m,
            config.density_kg_m3, config.youngs_modulus_pa, config.damping,
            config.physics_dt_s, config.control_dt_s, config.chamber_time_constant_s,
        )
        if not all(np.isfinite(value) and value > 0 for value in positive):
            raise ValueError("Arm dimensions, material, damping and time values must be positive")
        if not -1.0 < config.poisson_ratio <= 0.5:
            raise ValueError("poisson_ratio must be in (-1, 0.5]")
        if type(config.top_view_up_is_rear) is not bool:
            raise ValueError("top_view_up_is_rear must be a boolean")
        if type(config.elements_per_segment) is not int or config.elements_per_segment < 2:
            raise ValueError("Use at least two rod elements per segment")
        self.substeps = round(config.control_dt_s / config.physics_dt_s)
        if self.substeps < 1 or not np.isclose(
            config.control_dt_s, self.substeps * config.physics_dt_s, atol=1e-12, rtol=0
        ):
            raise ValueError("The control step must contain an integer number of physics steps")
        self.activation_gain = -np.expm1(-config.physics_dt_s / config.chamber_time_constant_s)

        points = config.drive_points_m
        # Local fiber strain = mean + kappa_1 * y_material - kappa_2 * x_material.
        # y_material is rearward, so it is minus y_arm in the configuration.
        self.fiber_fit = np.linalg.pinv(
            np.column_stack([np.ones(4), -points[:, 1], -points[:, 0]])
        )
        self.youngs_modulus_pa = config.youngs_modulus_pa
        mass = config.section_mass_kg
        if mass is None:
            mass = config.density_kg_m3 * config.section_volume_m3
        if not np.isfinite(mass) or mass <= 0.0:
            raise ValueError("Section mass must be finite and positive")
        self.section_mass_kg = float(mass)
        self.set_max_length_ratio(config.max_length_ratio)
        configured_scales = config.section_bending_scales
        if configured_scales is None:
            configured_scales = np.ones(config.section_count)
        self._section_bending_scales = bending_scale_command(
            configured_scales, config.section_count,
        ).copy()
        self.reset()

    @property
    def time_s(self):
        return float(self.physics._time_tracker)

    def reset(self, gimbal_angles_deg=(0.0, 0.0, 0.0)):
        config = self.config
        self.gimbal = Gimbal(config.gimbal, gimbal_angles_deg)
        pose = self.gimbal.pose_at(0.0)
        self.activation = np.zeros(self.command_shape)
        self.physics = ElasticaSimulator(config.physics_dt_s)
        area = config.width_m * config.depth_m
        equivalent_radius = np.sqrt(area / np.pi)
        self.rod = ea.CosseratRod.straight_rod(
            config.section_count * config.elements_per_segment,
            pose.position_m,
            -pose.rotation[:, 2],
            pose.rotation[:, 0],
            config.section_count * config.segment_length_m,
            equivalent_radius,
            self.section_mass_kg / config.section_volume_m3,
            youngs_modulus=self.youngs_modulus_pa,
            shear_modulus=self.youngs_modulus_pa / (2.0 * (1.0 + config.poisson_ratio)),
        )
        self.rod.bend_matrix[:2, :2] *= self._bending_factors(self._section_bending_scales)
        self.physics.append(self.rod)
        self.physics.constrain(self.rod).using(
            RotatingClamp, gimbal=self.gimbal,
            constrained_position_idx=(0,), constrained_director_idx=(0,),
        )
        self.physics.add_forcing_to(self.rod).using(
            ea.GravityForces, acc_gravity=np.asarray(GRAVITY_M_S2)
        )
        self.physics.dampen(self.rod).using(
            ea.AnalyticalLinearDamper, damping_constant=config.damping,
            time_step=config.physics_dt_s,
        )
        self.physics.finalize()
        return self.observe()

    def set_youngs_modulus(self, youngs_modulus_pa):
        """Change the rod stiffness at its current pose, with fixed Poisson ratio."""
        modulus = float(youngs_modulus_pa)
        if not np.isfinite(modulus) or modulus <= 0.0:
            raise ValueError("Young's modulus must be finite and positive")
        if modulus == self.youngs_modulus_pa:
            return
        scale = modulus / self.youngs_modulus_pa
        # With fixed ν, both E and G scale linearly. Keep the integrator's
        # matrix storage, pose, velocities, and rest strain in place.
        self.rod.shear_matrix *= scale
        self.rod.bend_matrix *= scale
        self.youngs_modulus_pa = modulus

    def set_section_mass(self, mass_kg):
        """Set the common section mass, scaling distributed load and inertia."""
        mass = float(mass_kg)
        if not np.isfinite(mass) or mass <= 0.0:
            raise ValueError("Section mass must be finite and positive")
        if mass == self.section_mass_kg:
            return
        factor = mass / self.section_mass_kg
        self.rod.density *= factor
        self.rod.mass *= factor
        self.rod.mass_second_moment_of_inertia *= factor
        self.rod.inv_mass_second_moment_of_inertia /= factor
        # Uniform mass scaling preserves the damper's mass-to-inertia ratio.
        self.section_mass_kg = mass

    def set_max_length_ratio(self, ratio):
        """Set the free length at maximum drive relative to the neutral length."""
        ratio = float(ratio)
        if not np.isfinite(ratio) or ratio < 1.0:
            raise ValueError("Maximum length ratio must be finite and at least 1")
        self.max_length_ratio = ratio

    def _bending_factors(self, scales):
        elements = np.repeat(scales, self.config.elements_per_segment)
        # Equal-length halves on either side of a joint act in series.
        return 2.0 / (1.0 / elements[:-1] + 1.0 / elements[1:])

    def set_section_bending_scales(self, value):
        """Scale bending about the two transverse material axes in each section."""
        scales = bending_scale_command(value, self.config.section_count)
        if np.array_equal(scales, self._section_bending_scales):
            return
        old = self._bending_factors(self._section_bending_scales)
        self.rod.bend_matrix[:2, :2] *= self._bending_factors(scales) / old
        self._section_bending_scales = scales.copy()

    def _update_rest_strain(self, command):
        self.activation += self.activation_gain * (command - self.activation)
        fiber_strain = (self.max_length_ratio - 1.0) * self.activation
        strains = fiber_strain @ self.fiber_fit.T
        element_strains = np.repeat(strains, self.config.elements_per_segment, axis=0)
        self.rod.rest_sigma[2] = element_strains[:, 0]
        # Curvature variables live at interfaces between adjacent elements.
        self.rod.rest_kappa[:2] = 0.5 * (
            element_strains[:-1, 1:] + element_strains[1:, 1:]
        ).T

    def step(self, command, gimbal_angles_deg=None):
        command = arm_command(command, self.config.section_count)
        if gimbal_angles_deg is not None:
            self.gimbal.set_sample(gimbal_angles_deg, self.time_s, self.config.control_dt_s)

        for _ in range(self.substeps):
            self._update_rest_strain(command)
            self.physics.step()
        # PositionVerlet last constrains rates at the kick, half a step
        # before the saved position. Sample the prescribed clamp at the end.
        self.physics._constrain_rates(self.time_s)
        state = self.observe()
        if not all(np.isfinite(values).all() for values in (
            state.nodes_m, state.element_rotations, state.tip_velocity_m_s, state.tip_omega_rad_s
        )):
            raise FloatingPointError(f"Nonfinite rod state at {state.time_s:.4f} s")
        return state

    def observe(self):
        nodes = self.rod.position_collection.T.copy()
        material_to_world = self.rod.director_collection.transpose(2, 1, 0)
        rotations = material_to_world @ NEUTRAL_DIRECTORS
        element_lengths = np.linalg.norm(np.diff(nodes, axis=0), axis=1)
        return ArmState(
            time_s=self.time_s,
            nodes_m=nodes,
            element_rotations=rotations,
            flange_rotation=rotations[0].copy(),
            flange_velocity_m_s=self.rod.velocity_collection[:, 0].copy(),
            flange_omega_rad_s=material_to_world[0] @ self.rod.omega_collection[:, 0],
            tip_position_m=nodes[-1].copy(),
            tip_rotation=rotations[-1].copy(),
            tip_velocity_m_s=self.rod.velocity_collection[:, -1].copy(),
            tip_omega_rad_s=material_to_world[-1] @ self.rod.omega_collection[:, -1],
            section_lengths_m=element_lengths.reshape(self.command_shape[0], -1).sum(axis=1),
            gimbal=self.gimbal.pose_at(self.time_s),
            chamber_activation=self.activation.copy(),
            youngs_modulus_pa=self.youngs_modulus_pa,
            section_bending_scales=self._section_bending_scales.copy(),
            section_mass_kg=self.section_mass_kg,
            max_length_ratio=self.max_length_ratio,
        )
