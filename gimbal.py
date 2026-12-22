"""Prescribe the three physical output angles of the hanging rotary clamp."""

from dataclasses import dataclass

import numpy as np
from scipy.spatial.transform import Rotation


ANGLE_LIMITS_DEG = (180.0, 90.0, 180.0)


def vector3(value, name):
    vector = np.asarray(value, dtype=float)
    if vector.shape != (3,) or not np.isfinite(vector).all():
        raise ValueError(f"{name} must contain three finite values")
    return vector


def output_angles_deg(value):
    angles = vector3(value, "Output angles [1, 2, 3]")
    if np.any(np.abs(angles) > ANGLE_LIMITS_DEG):
        raise ValueError("Output angles must be within ±180°, ±90°, ±180°")
    return angles


def unit_axis(value, name):
    axis = vector3(value, name)
    length = np.linalg.norm(axis)
    if length == 0.0:
        raise ValueError(f"{name} must be nonzero")
    return axis / length


@dataclass(frozen=True)
class GimbalConfig:
    pivot_m: tuple[float, float, float]
    flange_offset_m: tuple[float, float, float]
    swing_axis: tuple[float, float, float]
    spin_axis: tuple[float, float, float]


@dataclass(frozen=True)
class GimbalPose:
    position_m: np.ndarray
    rotation: np.ndarray
    velocity_m_s: np.ndarray
    omega_rad_s: np.ndarray
    yaw_rotation: np.ndarray
    swing_rotation: np.ndarray
    output_angles_deg: np.ndarray


class Gimbal:
    """Yaw carries the swing axis. Swing carries the flange offset and spin axis."""

    def __init__(self, config, angles_deg=(0.0, 0.0, 0.0)):
        self.pivot_m = vector3(config.pivot_m, "pivot_m")
        self.offset_m = vector3(config.flange_offset_m, "flange_offset_m")
        self.axes = np.stack((
            [0.0, 0.0, -1.0],  # Front turns to right for a positive yaw.
            unit_axis(config.swing_axis, "swing_axis"),
            unit_axis(config.spin_axis, "spin_axis"),
        ))
        self.target_rad = np.deg2rad(output_angles_deg(angles_deg))
        self.start_rad = self.target_rad
        self.start_s = 0.0
        self.end_s = 0.0
        self._static_pose = self.forward(self.target_rad, np.zeros(3))
        self._cached_time = None
        self._cached_pose = None

    def forward(self, angles_rad, rates_rad_s):
        angles = vector3(angles_rad, "Output angles in radians")
        rates = vector3(rates_rad_s, "Output angular rates")
        yaw, swing, spin = Rotation.from_rotvec(self.axes * angles[:, None]).as_matrix()
        moving_frame = yaw @ swing
        lever = moving_frame @ self.offset_m
        swing_omega = rates[0] * self.axes[0] + rates[1] * (yaw @ self.axes[1])
        return GimbalPose(
            position_m=self.pivot_m + lever,
            rotation=moving_frame @ spin,
            velocity_m_s=np.cross(swing_omega, lever),
            omega_rad_s=swing_omega + rates[2] * (moving_frame @ self.axes[2]),
            yaw_rotation=yaw,
            swing_rotation=moving_frame,
            output_angles_deg=np.rad2deg(angles),
        )

    def set_sample(self, angles_deg, time_s, interval_s):
        """Reach the supplied output angles at the end of this sample."""
        target = np.deg2rad(output_angles_deg(angles_deg))
        if np.array_equal(target, self.target_rad):
            return
        self.start_rad = self.target_rad
        self.target_rad = target
        self.start_s = time_s
        self.end_s = time_s + interval_s
        self._static_pose = None
        self._cached_time = None

    def pose_at(self, time_s):
        if self._static_pose is not None:
            return self._static_pose
        if time_s >= self.end_s - 1e-12:
            self._static_pose = self.forward(self.target_rad, np.zeros(3))
            return self._static_pose
        if time_s != self._cached_time:
            interval = self.end_s - self.start_s
            fraction = np.clip((time_s - self.start_s) / interval, 0.0, 1.0)
            # Smoothly connect prescribed samples, with zero endpoint rates.
            displacement = self.target_rad - self.start_rad
            blend = fraction**2 * (3.0 - 2.0 * fraction)
            blend_rate = 6.0 * fraction * (1.0 - fraction) / interval
            self._cached_pose = self.forward(
                self.start_rad + blend * displacement, blend_rate * displacement,
            )
            self._cached_time = time_s
        return self._cached_pose
