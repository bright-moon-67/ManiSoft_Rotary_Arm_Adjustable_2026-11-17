"""Serve the simulator and its browser controls over a local SSH forward."""

import argparse
from dataclasses import replace
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
from pathlib import Path
from threading import Lock
from urllib.parse import urlsplit
import webbrowser

import numpy as np

from arm_sim import DEFAULT_CONFIG, SECTION_COUNTS, ArmConfig, ExtensibleArm, arm_command, bending_scale_command
from gimbal import ANGLE_LIMITS_DEG, output_angles_deg


UI_DIR = Path(__file__).with_name("ui")
ASSETS = {
    "/": ("index.html", "text/html"),
    "/style.css": ("style.css", "text/css"),
    "/scene.js": ("scene.js", "text/javascript"),
    "/controls.js": ("controls.js", "text/javascript"),
}
FRAME_SAMPLES = 5
UI_ANGLE_RATE_DEG_S = 150.0
UI_MODULUS_MIN_MPA = 0.1
UI_MODULUS_MAX_MPA = 10.0
UI_BENDING_MIN_SCALE = 0.02
UI_BENDING_MAX_SCALE = 1.0
UI_SECTION_MASS_MIN_KG = 0.2
UI_SECTION_MASS_MAX_KG = 1.0
UI_MAX_LENGTH_RATIO = 2.0


class SectionCountChanged(ValueError):
    """A request belongs to a view of a different arm configuration."""


def snapshot(state):
    return {
        "time_s": state.time_s,
        "angles_deg": state.gimbal.output_angles_deg.tolist(),
        "yaw_rotation": state.gimbal.yaw_rotation.tolist(),
        "swing_rotation": state.gimbal.swing_rotation.tolist(),
        "nodes_m": state.nodes_m.tolist(),
        "element_rotations": state.element_rotations.tolist(),
        "tip_position_m": state.tip_position_m.tolist(),
        "section_lengths_m": state.section_lengths_m.tolist(),
        "youngs_modulus_mpa": state.youngs_modulus_pa / 1e6,
        "section_bending_scales": state.section_bending_scales.tolist(),
        "section_mass_kg": state.section_mass_kg,
        "max_length_ratio": state.max_length_ratio,
    }


class Simulation:
    def __init__(self, config):
        self.lock = Lock()
        self.arm = ExtensibleArm(config)
        self.command = np.zeros(self.arm.command_shape)
        self.arm.step(self.command)  # Warm up the integrator before accepting requests.
        self.state = self.arm.reset()
        self.angles = np.zeros(3)
        self.bending_profile = self.state.section_bending_scales.tolist()
        base_mpa = config.youngs_modulus_pa / 1e6
        self.metadata = {
            "angle_limits_deg": ANGLE_LIMITS_DEG,
            "control_dt_s": config.control_dt_s,
            "frame_dt_s": FRAME_SAMPLES * config.control_dt_s,
            "pivot_m": config.gimbal.pivot_m,
            "flange_offset_m": config.gimbal.flange_offset_m,
            "width_m": config.width_m,
            "depth_m": config.depth_m,
            "elements_per_segment": config.elements_per_segment,
            "segment_length_m": config.segment_length_m,
            "drive_points_m": config.drive_points_m.tolist(),
            "section_count_options": SECTION_COUNTS,
            "youngs_modulus_limits_mpa": [
                min(UI_MODULUS_MIN_MPA, base_mpa),
                max(UI_MODULUS_MAX_MPA, base_mpa),
            ],
            "section_bending_scale_limits": [
                min(UI_BENDING_MIN_SCALE, *self.bending_profile),
                max(UI_BENDING_MAX_SCALE, *self.bending_profile),
            ],
            "section_mass_limits_kg": [
                min(UI_SECTION_MASS_MIN_KG, self.state.section_mass_kg),
                max(UI_SECTION_MASS_MAX_KG, self.state.section_mass_kg),
            ],
            "max_length_ratio_limits": [1.0, max(UI_MAX_LENGTH_RATIO, self.state.max_length_ratio)],
        }

    def _info(self):
        return {
            "config": {**self.metadata, "section_count": self.arm.config.section_count},
            "state": snapshot(self.state),
            "command": {"angles_deg": self.angles.tolist(), "arm": self.command.ravel().tolist()},
        }

    def info(self):
        with self.lock:
            return self._info()

    def _check_section_count(self, request, field="section_count"):
        count = self.arm.config.section_count
        if field in request and request[field] != count:
            raise SectionCountChanged(f"The current arm has {count} sections")

    def reset(self, request=None):
        with self.lock:
            self._check_section_count(request or {})
            self.state = self.arm.reset()
            self.angles.fill(0)
            self.command.fill(0)
            return snapshot(self.state)

    def _material_settings(self, request):
        def bounded(name, current, limits):
            value = float(request.get(name, current))
            low, high = self.metadata[limits]
            if not low <= value <= high:
                raise ValueError(f"{name} must be within {low:g}–{high:g}")
            return value

        modulus = bounded("youngs_modulus_mpa", self.state.youngs_modulus_pa / 1e6,
                          "youngs_modulus_limits_mpa")
        mass = bounded("section_mass_kg", self.state.section_mass_kg, "section_mass_limits_kg")
        ratio = bounded("max_length_ratio", self.state.max_length_ratio, "max_length_ratio_limits")
        scales = bending_scale_command(
            request.get("section_bending_scales", self.state.section_bending_scales),
            self.arm.config.section_count,
        )
        low, high = self.metadata["section_bending_scale_limits"]
        if np.any((scales < low) | (scales > high)):
            raise ValueError(f"Section bending scales must be within {low:g}–{high:g}")
        return modulus * 1e6, mass, ratio, scales

    def switch_sections(self, request):
        count = request.get("section_count")
        if type(count) is not int or count not in SECTION_COUNTS:
            raise ValueError("The arm must have two, three or four sections")
        with self.lock:
            self._check_section_count(request, "previous_section_count")
            if count == self.arm.config.section_count:
                return self._info()
            modulus, mass, ratio, scales = self._material_settings(request)
            profile = self.bending_profile.copy()
            profile[:len(scales)] = scales.tolist()
            profile.extend([profile[-1]] * max(0, count - len(profile)))
            config = replace(
                self.arm.config,
                section_count=count,
                youngs_modulus_pa=modulus,
                section_mass_kg=mass,
                max_length_ratio=ratio,
                section_bending_scales=tuple(profile[:count]),
            )
            arm = ExtensibleArm(config)
            self.arm = arm
            self.state = arm.observe()
            self.command = np.zeros(arm.command_shape)
            self.angles.fill(0)
            self.bending_profile = profile
            return self._info()

    def step(self, request):
        if not isinstance(request, dict):
            raise ValueError("Expected a JSON object")
        target = output_angles_deg(request.get("angles_deg"))
        with self.lock:
            self._check_section_count(request)
            command = arm_command(request.get("arm"), self.arm.config.section_count)
            modulus, mass, ratio, scales = self._material_settings(request)
            self.arm.set_youngs_modulus(modulus)
            self.arm.set_section_mass(mass)
            self.arm.set_max_length_ratio(ratio)
            self.arm.set_section_bending_scales(scales)
            max_change = UI_ANGLE_RATE_DEG_S * self.arm.config.control_dt_s
            self.angles = target
            self.command = command
            for _ in range(FRAME_SAMPLES):
                current = self.state.gimbal.output_angles_deg
                angles = np.clip(target, current - max_change, current + max_change)
                self.state = self.arm.step(command, angles)
            return snapshot(self.state)


class Handler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"

    def log_message(self, format, *args):
        # Slider updates would otherwise fill the log during every run.
        return

    def send_body(self, status, content_type, body):
        self.send_response(status)
        self.send_header("Content-Type", f"{content_type}; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(body)

    def send_json(self, payload, status=HTTPStatus.OK):
        body = json.dumps(payload, separators=(",", ":"), allow_nan=False).encode("utf-8")
        self.send_body(status, "application/json", body)

    def do_GET(self):
        path = urlsplit(self.path).path
        if path == "/api/info":
            self.send_json(self.server.simulation.info())
        elif path in ASSETS:
            filename, content_type = ASSETS[path]
            self.send_body(HTTPStatus.OK, content_type, (UI_DIR / filename).read_bytes())
        else:
            self.send_json({"error": "Unknown path"}, HTTPStatus.NOT_FOUND)

    def do_POST(self):
        path = urlsplit(self.path).path
        simulation = self.server.simulation
        actions = {"/api/step": simulation.step, "/api/reset": simulation.reset,
                   "/api/sections": simulation.switch_sections}
        if path not in actions:
            self.send_json({"error": "Unknown path"}, HTTPStatus.NOT_FOUND)
            return
        try:
            size = int(self.headers.get("Content-Length", "0"))
            if self.headers.get_content_type() != "application/json" or not 0 < size <= 4096:
                self.close_connection = True
                raise ValueError("Expected a JSON body of at most 4096 bytes")
            payload = json.loads(self.rfile.read(size))
            if not isinstance(payload, dict):
                raise ValueError("Expected a JSON object")
            self.send_json(actions[path](payload))
        except SectionCountChanged as exc:
            self.send_json({"error": str(exc)}, HTTPStatus.CONFLICT)
        except (TypeError, ValueError) as exc:
            self.send_json({"error": str(exc)}, HTTPStatus.BAD_REQUEST)
        except FloatingPointError as exc:
            self.send_json({"error": str(exc)}, HTTPStatus.INTERNAL_SERVER_ERROR)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--port", type=int, default=18766)
    parser.add_argument("--open-browser", action="store_true")
    args = parser.parse_args()
    simulation = Simulation(ArmConfig.load(args.config))
    with ThreadingHTTPServer(("127.0.0.1", args.port), Handler) as server:
        server.simulation = simulation
        address = f"http://127.0.0.1:{server.server_port}/"
        print(f"Soft arm UI ready at {address}", flush=True)
        if args.open_browser:
            webbrowser.open(address)
        try:
            server.serve_forever()
        except KeyboardInterrupt:
            pass


if __name__ == "__main__":
    main()
