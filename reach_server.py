"""Local target-control UI. PyElastica runs here, PyTorch in the .venv-torch environment."""
import argparse
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import math
import os
from pathlib import Path
import subprocess
import threading
import time
import webbrowser

import numpy as np

from arm_sim import ExtensibleArm
from web_server import snapshot

ROOT = Path(__file__).resolve().parent


def find_torch_python():
    explicit = os.environ.get("MANISOFT_TORCH_PYTHON")
    if explicit:
        return Path(explicit)
    candidates = (
        ROOT / ".venv-torch" / ("Scripts/python.exe" if os.name == "nt" else "bin/python"),
        Path.home() / ".conda" / "envs" / "d2l" / "python.exe",
    )
    return next((path for path in candidates if path.is_file()), candidates[0])


TORCH_PYTHON = find_torch_python()
ASSETS = {"reach.html": "text/html", "reach.js": "text/javascript", "mpc.html": "text/html",
          "reach.css": "text/css", "scene.js": "text/javascript", "style.css": "text/css",
          "replay.html": "text/html", "replay.js": "text/javascript", "motions.js": "text/javascript"}
BUSY = threading.Lock()
STOP = threading.Event()


def run_mpc(options, send):
    arm = ExtensibleArm()
    start = time.monotonic()
    with subprocess.Popen([str(TORCH_PYTHON), "-B", "-m", "diffmanisoft.optimization.mpc"],
                          cwd=ROOT, stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                          text=True, encoding="utf-8") as worker:
        worker.stdin.write(json.dumps(options) + "\n")
        for step in range(1, options["steps"] + 1):
            if STOP.is_set():
                break
            rod = arm.rod
            feedback = dict(position=rod.position_collection.T.tolist(),
                            directors=rod.director_collection.transpose(2, 0, 1).tolist(),
                            velocity=rod.velocity_collection.T.tolist(),
                            omega=rod.omega_collection.T.tolist(),
                            activation=arm.activation.tolist(), time_s=arm.time_s)
            worker.stdin.write(json.dumps(feedback, allow_nan=False) + "\n")
            worker.stdin.flush()
            line = worker.stdout.readline()
            if not line:
                raise RuntimeError("MPC 求解器退出，请检查启动窗口。")
            row = json.loads(line)
            state = arm.step(row["command"])
            tip = state.tip_position_m * 1000
            error = np.linalg.norm(tip - options["target"])
            send(dict(row, frame=snapshot(state), iteration=step, error=float(error),
                      elapsed=time.monotonic() - start))


def run_target(target, send):
    start = time.monotonic()
    arm = ExtensibleArm()
    best_frames = None
    best_hold = float("inf")
    best_index = None
    with subprocess.Popen([str(TORCH_PYTHON), "-B", "-m", "diffmanisoft.optimization.reaching"],
                          cwd=ROOT, stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                          text=True, encoding="utf-8") as process:
        process.stdin.write(json.dumps(target) + "\n")
        process.stdin.flush()
        for line in process.stdout:
            record = json.loads(line)
            if "evaluate" in record:
                frames = [snapshot(arm.reset())]
                for _ in range(round(2.0 / arm.config.control_dt_s)):
                    frames.append(snapshot(arm.step(record["evaluate"])))
                tips = np.array([frame["tip_position_m"] for frame in frames]) * 1000
                hold_steps = round(0.5 / arm.config.control_dt_s)
                hold = np.linalg.norm(tips[-hold_steps-1:] - target, axis=1).max().item()
                if hold < best_hold:
                    best_hold, best_frames = hold, frames
                process.stdin.write(json.dumps([tips[-1].tolist(), hold]) + "\n")
                process.stdin.flush()
            elif "best" in record:
                best_index = record["best"]
            else:
                send(dict(record, elapsed=time.monotonic() - start))
        if process.wait() or best_index is None:
            raise RuntimeError(f"求解失败，请检查 PyTorch 环境：{TORCH_PYTHON}")
    send(dict(frames=best_frames, best=best_index))


class Handler(BaseHTTPRequestHandler):
    def do_GET(self):
        name = self.server.home if self.path == "/" else self.path[1:]
        if name == "initial":
            self.reply("application/json", self.server.initial)
        elif name in ASSETS:
            self.reply(ASSETS[name], (ROOT / "ui" / name).read_bytes())
        else:
            self.send_error(404)

    def reply(self, mime, data):
        self.send_response(200)
        self.send_header("Content-Type", mime + "; charset=utf-8")
        self.send_header("Content-Length", str(len(data)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(data)

    def emit(self, record):
        self.wfile.write((json.dumps(record, allow_nan=False) + "\n").encode())
        self.wfile.flush()

    def do_POST(self):
        if self.path == "/mpc/stop" and self.headers.get_content_type() == "application/json":
            STOP.set()
            return self.reply("application/json", b"{}")
        if self.path not in ("/reach", "/mpc") or self.headers.get_content_type() != "application/json":
            return self.send_error(400)
        try:
            size = int(self.headers["Content-Length"] or 0)
            if not 0 < size <= 512:
                raise ValueError
            request = json.loads(self.rfile.read(size))
            target = request
            if self.path == "/mpc":
                if not isinstance(request, dict):
                    raise ValueError
                for key, minimum, maximum in (("horizon", 2, 8), ("steps", 1, 100), ("iterations", 1, 5)):
                    if type(request.get(key)) is not int or not minimum <= request[key] <= maximum:
                        raise ValueError
                target = request.get("target")
            if not isinstance(target, list) or len(target) != 3 or not all(
                    type(v) in (int, float) and abs(v) <= 10000 and math.isfinite(v) for v in target):
                raise ValueError
        except (ValueError, UnicodeError):
            return self.send_error(400)
        if not BUSY.acquire(blocking=False):
            return self.send_error(409)
        try:
            self.send_response(200)
            self.send_header("Content-Type", "application/x-ndjson")
            self.end_headers()
            try:
                if self.path == "/mpc":
                    STOP.clear()
                    run_mpc(request, self.emit)
                else:
                    run_target(target, self.emit)
            except (BrokenPipeError, ConnectionResetError):
                return
            except Exception as exc:
                print(repr(exc), flush=True)
                self.emit({"failure": str(exc)})
        finally:
            BUSY.release()


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--open-browser", action="store_true")
    parser.add_argument("--mpc", action="store_true")
    parser.add_argument("--port", type=int, default=0)
    args = parser.parse_args()
    if not TORCH_PYTHON.is_file():
        raise FileNotFoundError(TORCH_PYTHON)
    arm = ExtensibleArm()
    config = json.loads((ROOT / "arm_config.json").read_text(encoding="utf-8"))
    with ThreadingHTTPServer(("127.0.0.1", args.port), Handler) as server:
        server.home = "mpc.html" if args.mpc else "reach.html"
        server.initial = json.dumps(dict(config={**config["arm"], **config["gimbal"]},
                                         state=snapshot(arm.observe()))).encode()
        url = f"http://127.0.0.1:{server.server_port}/"
        print(url, flush=True)
        if args.open_browser:
            webbrowser.open(url)
        try:
            server.serve_forever()
        except KeyboardInterrupt:
            pass
