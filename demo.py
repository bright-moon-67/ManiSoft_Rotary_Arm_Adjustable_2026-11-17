"""Verify and replay the rotary gimbal and extensible soft arm."""

import argparse
import json
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation

from arm_sim import ArmConfig, DEFAULT_CONFIG, ExtensibleArm
from gimbal import ANGLE_LIMITS_DEG, Gimbal


def hold(arm, command, seconds, angles=None):
    current = arm.observe().gimbal.output_angles_deg
    max_change = 150.0 * arm.config.control_dt_s
    for _ in range(round(seconds / arm.config.control_dt_s)):
        if angles is not None:
            current += np.clip(np.asarray(angles) - current, -max_change, max_change)
        state = arm.step(command, current)
    return state


def check_clamp(state):
    np.testing.assert_allclose(state.nodes_m[0], state.gimbal.position_m, atol=1e-10)
    np.testing.assert_allclose(state.flange_rotation, state.gimbal.rotation, atol=1e-10)
    np.testing.assert_allclose(state.flange_velocity_m_s, state.gimbal.velocity_m_s, atol=1e-8)
    np.testing.assert_allclose(state.flange_omega_rad_s, state.gimbal.omega_rad_s, atol=1e-8)


def verify_gimbal(config):
    gimbal = Gimbal(config)
    offset = np.asarray(config.flange_offset_m)
    pivot = np.asarray(config.pivot_m)
    zero = gimbal.forward(np.zeros(3), np.zeros(3))
    np.testing.assert_allclose(zero.position_m, pivot + offset, atol=1e-12)
    np.testing.assert_allclose(zero.rotation, np.eye(3), atol=1e-12)
    rz = Rotation.from_rotvec([0.0, 0.0, -90.0], degrees=True).as_matrix()
    swing_axis = np.asarray(config.swing_axis) / np.linalg.norm(config.swing_axis)
    rx = Rotation.from_rotvec(swing_axis * 10.0, degrees=True).as_matrix()
    spin_axis = np.asarray(config.spin_axis) / np.linalg.norm(config.spin_axis)
    rs = Rotation.from_rotvec(spin_axis * 10.0, degrees=True).as_matrix()

    checks = {}
    cases = (
        ("yaw_right", [90, 0, 0], rz, rz, rz),
        ("yaw_left", [-90, 0, 0], rz.T, rz.T, rz.T),
        ("spin_right", [0, 0, 10], np.eye(3), np.eye(3), rs),
        ("spin_left", [0, 0, -10], np.eye(3), np.eye(3), rs.T),
        ("swing_forward", [0, 10, 0], np.eye(3), rx, rx),
        ("swing_backward", [0, -10, 0], np.eye(3), rx.T, rx.T),
        ("combined", [90, 10, 10], rz, rz @ rx, rz @ rx @ rs),
    )
    for name, command, yaw_frame, swing_frame, flange_frame in cases:
        pose = gimbal.forward(np.deg2rad(command), np.zeros(3))
        np.testing.assert_allclose(pose.output_angles_deg, command, atol=1e-10)
        np.testing.assert_allclose(pose.position_m, pivot + swing_frame @ offset, atol=1e-12)
        np.testing.assert_allclose(pose.yaw_rotation, yaw_frame, atol=1e-12)
        np.testing.assert_allclose(pose.rotation, flange_frame, atol=1e-12)
        np.testing.assert_allclose(np.linalg.norm(pose.position_m - pivot),
                                   np.linalg.norm(offset), atol=1e-12)
        checks[name] = {
            "output_angles_deg": pose.output_angles_deg.tolist(),
            "flange_position_mm": (1000.0 * (pose.position_m - pivot)).tolist(),
        }

    for sign in (-1, 1):
        limits = sign * np.asarray(ANGLE_LIMITS_DEG)
        np.testing.assert_allclose(Gimbal(config, limits).pose_at(0).output_angles_deg, limits)
        for index in range(3):
            invalid = limits.copy()
            invalid[index] += sign * 0.01
            try:
                gimbal.set_sample(invalid, 0.0, 0.02)
            except ValueError:
                continue
            raise AssertionError(f"Accepted an out-of-range angle: {invalid}")

    # Verify the rates passed to the rod clamp against central differences.
    q = np.deg2rad([27, 17, -8])
    qdot = np.deg2rad([21, -13, 9])
    delta_t = 1e-5
    current = gimbal.forward(q, qdot)
    before = gimbal.forward(q - delta_t * qdot, qdot)
    after = gimbal.forward(q + delta_t * qdot, qdot)
    rotation_delta = Rotation.from_matrix(after.rotation @ before.rotation.T).as_rotvec()
    np.testing.assert_allclose((after.position_m - before.position_m) / (2 * delta_t),
                               current.velocity_m_s, atol=1e-8)
    np.testing.assert_allclose(rotation_delta / (2 * delta_t), current.omega_rad_s, atol=1e-8)
    return checks


def verify_self_weight(arm):
    zero = np.zeros(arm.command_shape)
    modulus = arm.youngs_modulus_pa
    unloaded = arm.reset([0, 90, 0])
    lifted = hold(arm, zero, 5.0)
    arm.set_youngs_modulus(modulus / 2)
    np.testing.assert_array_equal(arm.observe().nodes_m, lifted.nodes_m)
    softer = hold(arm, zero, 5.0)
    arm.set_youngs_modulus(modulus)
    initial_z = unloaded.tip_position_m[2]
    sag = 1000.0 * (initial_z - lifted.tip_position_m[2])
    softer_sag = 1000.0 * (initial_z - softer.tip_position_m[2])
    assert 0 < sag < softer_sag, (sag, softer_sag)
    return {
        "swing_deg": 90,
        "reference_youngs_modulus_mpa": modulus / 1e6,
        "reference_tip_drop_mm": sag,
        "lower_youngs_modulus_mpa": modulus / 2e6,
        "lower_tip_drop_mm": softer_sag,
        "hold_time_per_modulus_s": 5.0,
    }


def verify(arm):
    config = arm.config
    zero = np.zeros(arm.command_shape)
    initial = arm.reset()
    n = config.elements_per_segment
    np.testing.assert_allclose(initial.section_lengths_m, config.segment_length_m, atol=1e-12)
    np.testing.assert_allclose(initial.nodes_m[0], initial.gimbal.position_m, atol=1e-12)
    resting = hold(arm, zero, 0.60)
    extended = hold(arm, np.ones(arm.command_shape), 1.30)
    recovered = hold(arm, zero, 1.30)
    # The neutral and driven sections both stretch slightly under their load.
    nominal_extension = config.segment_length_m * (arm.max_length_ratio - 1.0)
    np.testing.assert_allclose(
        extended.section_lengths_m - resting.section_lengths_m, nominal_extension, atol=0.00015,
    )
    np.testing.assert_allclose(recovered.section_lengths_m, resting.section_lengths_m, atol=0.00015)
    np.testing.assert_allclose(extended.tip_position_m[:2], resting.tip_position_m[:2], atol=1e-6)

    channel_checks = []
    front = 1 if config.top_view_up_is_rear else -1
    np.testing.assert_array_equal(
        np.sign(config.drive_points_m), [[1, front], [-1, front], [-1, -front], [1, -front]],
    )
    for segment in range(config.section_count):
        for channel, point in enumerate(config.drive_points_m):
            arm.reset()
            command = np.zeros(arm.command_shape)
            command[segment, channel] = 0.60
            state = hold(arm, command, 0.80)
            elongation = state.section_lengths_m - resting.section_lengths_m
            lateral = state.tip_position_m[:2] - resting.tip_position_m[:2]
            if nominal_extension > 0:
                assert np.argmax(elongation) == segment and elongation[segment] > 0
                assert np.all(lateral * (-point) > 0.0), (segment, channel, lateral)
            else:
                np.testing.assert_allclose(lateral, 0.0, atol=1e-9)
            channel_checks.append({
                "segment": segment + 1, "channel": channel + 1,
                "section_extension_mm": float(1000.0 * elongation[segment]),
                "tip_xy_change_mm": (1000.0 * lateral).tolist(),
            })

    arm.reset()
    joint_motion = hold(arm, zero, 0.6, [35, 20, -12])
    check_clamp(joint_motion)
    np.testing.assert_allclose(joint_motion.gimbal.output_angles_deg, [35, 20, -12], atol=1e-10)
    assert np.linalg.norm(joint_motion.nodes_m[0] - initial.nodes_m[0]) > 0.005
    assert np.linalg.norm(joint_motion.flange_rotation - initial.flange_rotation) > 0.1
    direct_sample = arm.step(zero, [36, 19, -10])
    check_clamp(direct_sample)
    np.testing.assert_allclose(direct_sample.gimbal.output_angles_deg, [36, 19, -10])
    check_clamp(arm.reset([180, 90, -180]))
    verify_gimbal_cases = verify_gimbal(config.gimbal)
    return {
        "status": "passed",
        "coordinate_frame": "right, front, up at the zero configuration",
        "actuator_xy_mm_by_channel": (1000.0 * config.drive_points_m).tolist(),
        "gimbal_cases": verify_gimbal_cases,
        "flange_offset_mm": (1000.0 * np.asarray(config.gimbal.flange_offset_m)).tolist(),
        "initial_section_lengths_mm": (1000.0 * initial.section_lengths_m).tolist(),
        "full_section_lengths_mm": (1000.0 * extended.section_lengths_m).tolist(),
        "recovered_section_lengths_mm": (1000.0 * recovered.section_lengths_m).tolist(),
        "channel_checks": channel_checks,
        "self_weight_checks": verify_self_weight(arm),
        "section_count": config.section_count,
        "section_mass_kg": float(arm.rod.mass.sum() / config.section_count),
        "max_length_ratio": arm.max_length_ratio,
        "element_count": config.section_count * n,
        "control_dt_s": config.control_dt_s,
        "physics_dt_s": config.physics_dt_s,
    }


def record(arm, frame_interval):
    zero = np.zeros(arm.command_shape)
    differential_arm = zero.copy()
    demo_channels = [(1, 0.35), (3, 0.70), (2, 0.60), (0, 0.45)]
    for section, (channel, value) in enumerate(demo_channels[:arm.config.section_count]):
        differential_arm[section, channel] = value
    phases = [
        ("Zero input", 0.6, zero, [0, 0, 0]),
        ("Angle 3 - arm spins right", 1.2, zero, [0, 0, 35]),
        ("Angle 2 - arm swings forward", 1.2, zero, [0, 22, 0]),
        ("Angle 1 - gimbal turns right", 1.2, zero, [50, 22, 0]),
        ("Return to zero", 0.8, zero, [0, 0, 0]),
        ("Four equal inputs per section", 1.3, np.ones(arm.command_shape), [0, 0, 0]),
        ("Independent section bending", 1.6, differential_arm, [0, 0, 0]),
        ("Release", 1.0, zero, [0, 0, 0]),
    ]
    states = [arm.reset()]
    commands, targets, frames = [], [], []
    angles = np.zeros(3)
    max_change = 150.0 * arm.config.control_dt_s
    for label, duration, command, target in phases:
        for _ in range(round(duration / arm.config.control_dt_s)):
            angles += np.clip(np.asarray(target) - angles, -max_change, max_change)
            state = arm.step(command, angles)
            check_clamp(state)
            commands.append(command)
            targets.append(angles.copy())
            states.append(state)
            if (len(states) - 1) % frame_interval == 0:
                frames.append((label, state))
    log = {
        "time_s": np.array([state.time_s for state in states]),
        "u_arm": np.asarray(commands).reshape(len(commands), -1),
        "gimbal_angles_deg": np.asarray(targets),
        "output_angles_deg": np.stack([state.gimbal.output_angles_deg for state in states]),
    }
    for name in (
        "nodes_m", "flange_rotation", "flange_velocity_m_s", "flange_omega_rad_s",
        "tip_position_m", "tip_rotation", "tip_velocity_m_s", "tip_omega_rad_s",
        "section_lengths_m", "chamber_activation",
    ):
        log[name] = np.stack([getattr(state, name) for state in states])
    return log, frames


def box_faces(center, size, rotation):
    corners = np.array([
        [-1, -1, -1], [1, -1, -1], [1, 1, -1], [-1, 1, -1],
        [-1, -1, 1], [1, -1, 1], [1, 1, 1], [-1, 1, 1],
    ])
    corners = center + (corners * np.asarray(size) / 2) @ rotation.T
    return corners[np.array([
        [0, 1, 2, 3], [4, 5, 6, 7], [0, 1, 5, 4],
        [1, 2, 6, 5], [2, 3, 7, 6], [3, 0, 4, 7],
    ])]


def render(frames, config, interval, output):
    import imageio_ffmpeg
    import matplotlib

    matplotlib.use("Agg")
    matplotlib.rcParams["animation.ffmpeg_path"] = imageio_ffmpeg.get_ffmpeg_exe()
    import matplotlib.pyplot as plt
    from matplotlib.animation import FFMpegWriter
    from mpl_toolkits.mplot3d.art3d import Poly3DCollection, Line3DCollection

    colors = ["#237b73", "#3777a7", "#ad6334", "#c35b80"][:config.section_count]
    fig = plt.figure(figsize=(8.4, 6))
    axis = fig.add_axes([.04, .15, .68, .76], projection="3d")
    section_view = fig.add_axes([.74, .55, .22, .28])
    pivot = np.asarray(config.gimbal.pivot_m)
    span = config.section_count * config.segment_length_m * config.max_length_ratio + np.linalg.norm(
        config.gimbal.flange_offset_m
    )
    x, y, z = pivot
    radius = max(.26, .55 * span)
    axis.set(xlim=(x - radius, x + radius), ylim=(y - radius, y + radius),
             zlim=(z - span - .04, z + .13),
             xticks=x + np.array([-.2, 0, .2]), yticks=y + np.array([-.2, 0, .2]),
             zticks=z + np.array([-.5, -.25, 0]),
             xlabel="X right (m)", ylabel="Y front (m)", zlabel="Z up (m)")
    axis.set_box_aspect((2 * radius, 2 * radius, span + .17))
    axis.view_init(elev=20, azim=-55)
    fig.suptitle(f"Hanging gimbal and {config.section_count}-section soft arm", y=.95)
    text = fig.text(.06, .07, "", family="monospace")

    beam = Poly3DCollection(
        box_faces(pivot + [0, 0, .09], [.29, .037, .032], np.eye(3)),
        facecolor="#aab4be", edgecolor="#54606d", linewidth=.45,
    )
    axis.add_collection3d(beam)
    motors = []
    for color in ("#697386", "#7b8598", "#697386"):
        mesh = Poly3DCollection([], facecolor=color, edgecolor="#434c5b", linewidth=.45)
        axis.add_collection3d(mesh, autolim=False)
        motors.append(mesh)
    link, = axis.plot([], [], [], linewidth=4, color="#535b68")
    ribs = []
    for color in colors:
        ring_collection = Line3DCollection([], colors=color, linewidths=1.5)
        axis.add_collection3d(ring_collection, autolim=False)
        ribs.append(ring_collection)
    front_line, = axis.plot([], [], [], color="#e1a648", linewidth=2.4, label="Front")
    axis.legend(frameon=False, loc="upper left")

    width = config.width_m
    depth = config.depth_m
    outline = np.array([[-.5, -.5, 0], [.5, -.5, 0], [.5, .5, 0],
                        [-.5, .5, 0], [-.5, -.5, 0]]) * [width, depth, 1]
    front = np.array([0, depth / 2.0, 0])
    section_view.plot(*(1000.0 * outline[:, :2]).T, color="#596473", linewidth=1.2)
    for channel, point in enumerate(1000.0 * config.drive_points_m, 1):
        section_view.text(*point, str(channel), ha="center", va="center", color="#223645")
    section_view.set(title="Drive channels", xlim=(-42, 42), ylim=(44, -44), aspect="equal")
    section_view.text(0, 36, "Front", ha="center", va="top", fontsize=8)
    section_view.text(0, -36, "Rear", ha="center", va="bottom", fontsize=8)
    section_view.axis("off")

    def update(label, state):
        yaw = state.gimbal.yaw_rotation
        for mesh, center, size in zip(
            motors, [[-.097, 0, 0], [0, 0, .025], [.097, 0, 0]],
            [[.080, .041, .042], [.076, .065, .102], [.080, .041, .042]],
        ):
            mesh.set_verts(box_faces(pivot + yaw @ np.asarray(center), size, yaw))
        link.set_data_3d(*np.vstack([pivot, state.nodes_m[0]]).T)
        n = config.elements_per_segment
        frame_indices = np.minimum(np.arange(len(state.nodes_m)), len(state.element_rotations) - 1)
        rotations = state.element_rotations[frame_indices]
        rings_in_world = state.nodes_m[:, None, :] + outline[None, :, :] @ rotations.transpose(0, 2, 1)
        for segment_id, collection in enumerate(ribs):
            start = segment_id * n
            collection.set_segments(rings_in_world[start:start + n + 1])
        front_line.set_data_3d(*(state.nodes_m + rotations @ front).T)
        yaw_deg, swing_deg, spin_deg = state.gimbal.output_angles_deg
        length_mm = 1000.0 * state.section_lengths_m.sum()
        text.set_text(
            f"{label}\nYaw {yaw_deg:5.1f} deg   Swing {swing_deg:5.1f} deg   "
            f"Spin {spin_deg:5.1f} deg   Arm {length_mm:5.1f} mm"
        )

    fps = 1.0 / (interval * config.control_dt_s)
    writer = FFMpegWriter(fps=fps, codec="libx264", extra_args=["-pix_fmt", "yuv420p"])
    with writer.saving(fig, str(output / "motion.mp4"), dpi=120):
        for label, state in frames:
            update(label, state)
            writer.grab_frame()
    best_frame = [frame for frame in frames if frame[0] == "Angle 1 - gimbal turns right"][-1]
    update(*best_frame)
    fig.savefig(output / "preview.png", dpi=120)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--output", type=Path, required=True, help="Create a new output directory")
    parser.add_argument("--render", action="store_true")
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)
    arm = ExtensibleArm(ArmConfig.load(args.config))
    (args.output / "configuration.json").write_bytes(args.config.read_bytes())
    with (args.output / "verification.json").open("w", encoding="utf-8") as stream:
        json.dump(verify(arm), stream, indent=2)
        stream.write("\n")
    print(f"Gimbal kinematics, stiffness, gravity sag and {arm.activation.size} channels verified", flush=True)
    frame_interval = 5
    log, frames = record(arm, frame_interval)
    np.savez_compressed(args.output / "motion.npz", **log)
    if args.render:
        render(frames, arm.config, frame_interval, args.output)


if __name__ == "__main__":
    main()
