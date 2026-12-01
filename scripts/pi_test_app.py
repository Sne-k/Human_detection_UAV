"""
A one-click test console for the payload, served by the Raspberry Pi.

Open it in a browser and you get the test's settings, a Start and a Stop
button, the camera's live view with what the payload detects drawn on it,
and live numbers: frame rate, people, tracks, the camera-motion estimate,
and the Pi's temperature and power warnings. A Preview button shows the
plain camera image without detection, for aiming the camera.

It runs the real payload (payload.main), not a copy, so what you watch is
what flies. Only the Python standard library is used for the web side, so
nothing beyond the payload's own dependencies is needed.

It listens on 127.0.0.1 by default: reach it through an SSH tunnel, which
scripts/launch_pi_test_app.ps1 sets up from the laptop with one click. Bind
to 0.0.0.0 only on a network you trust - there is no login.

Usage, on the Pi:

    python scripts/pi_test_app.py
    python scripts/pi_test_app.py --port 8080 --host 0.0.0.0
"""

import argparse
import glob
import json
import os
import subprocess
import sys
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))

ROOT = Path(__file__).resolve().parents[1]

MODELS = {
    "webcam": {
        "label": "Person detector for colour webcams (stock YOLO26n)",
        "weights": "yolo26n.pt",
        "imgsz": [480, 640],
        "sizes": [[320, 416], [384, 512], [480, 640]],
        "classes": [0],
        "conf": 0.35,
        "note": "Tests the whole payload live. Not this project's detector.",
    },
    "thermal": {
        "label": "Deployed thermal model MT-011b",
        "weights": "release/weights/best.pt",
        "imgsz": None,
        "sizes": [],
        "classes": None,
        "conf": 0.25,
        "note": "Needs a thermal camera. On a colour webcam it finds almost nothing.",
    },
}

DEFAULTS = {
    "model": "webcam",
    "source": "camera",
    "camera": "0",
    "conf": None,
    "cores": 2,
    "ego_scale": 1.0,
    "assoc_scale": 1.0,
    "imgsz": "320x416",
    "frames": 0,
    "record": False,
}

THROTTLE_FLAGS = {0: "under-voltage now", 1: "frequency capped now",
                  2: "throttled now", 3: "soft temperature limit now",
                  16: "under-voltage has occurred", 17: "frequency capping has occurred",
                  18: "throttling has occurred", 19: "soft temperature limit has occurred"}


def system_status():
    status = {"temperature_c": None, "throttled": None, "throttle_flags": []}

    try:
        status["temperature_c"] = round(
            int(Path("/sys/class/thermal/thermal_zone0/temp").read_text()) / 1000, 1)
    except (OSError, ValueError):
        pass

    try:
        out = subprocess.run(["vcgencmd", "get_throttled"], capture_output=True,
                             text=True, timeout=2).stdout
        value = int(out.strip().split("=")[1], 16)
        status["throttled"] = hex(value)
        status["throttle_flags"] = [n for b, n in THROTTLE_FLAGS.items() if value >> b & 1]
    except (OSError, IndexError, ValueError, subprocess.SubprocessError):
        pass

    return status


def cameras():
    found = sorted(glob.glob("/dev/v4l/by-id/*-video-index0"))
    out = []
    for path in found:
        real = os.path.realpath(path)
        index = real.replace("/dev/video", "")
        name = Path(path).name.replace("usb-", "").replace("-video-index0", "").replace("_", " ")
        out.append({"index": index, "name": name})
    return out or [{"index": "0", "name": "video0"}]


def placeholder(text):
    image = np.full((480, 640, 3), 32, np.uint8)
    for i, line in enumerate(text.split("\n")):
        cv2.putText(image, line, (24, 220 + 32 * i), cv2.FONT_HERSHEY_SIMPLEX,
                    0.7, (200, 200, 200), 1, cv2.LINE_AA)
    return cv2.imencode(".jpg", image)[1].tobytes()


class Session:
    """The one test that may run at a time, and what it is showing."""

    def __init__(self):
        self.lock = threading.Lock()
        self.thread = None
        self.stop_event = threading.Event()
        self.jpeg = placeholder("Ready.\nPress Preview to aim the camera,\nor Start to run the test.")
        self.jpeg_id = 0
        self.mode = "idle"
        self.params = dict(DEFAULTS)
        self.live = {}
        self.summary = None
        self.error = None
        self.started = None
        self.track_ids = set()

    @property
    def running(self):
        return self.thread is not None and self.thread.is_alive()

    def publish(self, image, quality=80):
        ok, buf = cv2.imencode(".jpg", image, [cv2.IMWRITE_JPEG_QUALITY, quality])
        if ok:
            with self.lock:
                self.jpeg = buf.tobytes()
                self.jpeg_id += 1

    def start(self, mode, params):
        if self.running:
            raise RuntimeError("A test is already running - stop it first.")

        self.stop_event = threading.Event()
        self.params = params
        self.mode = mode
        self.live = {}
        self.summary = None
        self.error = None
        self.track_ids = set()
        self.started = time.time()
        target = self._preview if mode == "preview" else self._run
        self.thread = threading.Thread(target=target, daemon=True)
        self.thread.start()

    def stop(self):
        self.stop_event.set()

    def _preview(self):
        try:
            capture = cv2.VideoCapture(int(self.params["camera"]), cv2.CAP_V4L2)
            if not capture.isOpened():
                raise RuntimeError(f"Could not open camera {self.params['camera']}")
            frames, t0 = 0, time.time()
            while not self.stop_event.is_set():
                ok, frame = capture.read()
                if not ok:
                    time.sleep(0.05)
                    continue
                frames += 1
                cv2.putText(frame, "PREVIEW - no detection", (10, 24),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 255), 2)
                self.publish(frame, 70)
                self.live = {"fps": round(frames / max(time.time() - t0, 1e-6), 1)}
            capture.release()
        except Exception as exc:  # noqa: BLE001
            self.error = str(exc)
        finally:
            self.mode = "idle"

    def _run(self):
        import payload

        p = self.params
        model = MODELS[p["model"]]

        try:
            # Restrict this run to the chosen cores. The inference engines
            # create their threads inside payload.main, from this thread, and
            # inherit its affinity.
            cores = max(1, min(int(p["cores"]), os.cpu_count() or 4))
            if hasattr(os, "sched_setaffinity"):
                os.sched_setaffinity(0, set(range(cores)))

            weights = ROOT / model["weights"]
            if not weights.exists():
                raise RuntimeError(f"Weights not found: {weights}")

            source = (str(p["camera"]) if p["source"] == "camera"
                      else str(ROOT / "release" / "benchmark" / "clip.mp4"))

            out_dir = ROOT / "runs_app" / time.strftime("%Y%m%d-%H%M%S")
            out_dir.mkdir(parents=True, exist_ok=True)

            argv = ["--source", source, "--weights", str(weights),
                    "--device", "cpu", "--threads", str(cores),
                    "--ego-scale", str(p["ego_scale"]),
                    "--assoc-scale", str(p["assoc_scale"]),
                    "--conf", str(p["conf"] if p["conf"] is not None else model["conf"]),
                    "--jsonl", str(out_dir / "detections.jsonl"),
                    "--summary", str(out_dir / "summary.json"),
                    "--progress", "100000"]

            if model["sizes"] and p["imgsz"] != "native":
                h, w = (int(v) for v in p["imgsz"].split("x"))
                if [h, w] not in model["sizes"]:
                    h, w = model["imgsz"]
                argv += ["--imgsz", str(h), str(w)]
            elif model["imgsz"]:
                argv += ["--imgsz", *(str(v) for v in model["imgsz"])]
            if model["classes"]:
                argv += ["--classes", *(str(c) for c in model["classes"])]
            if p["source"] == "clip":
                argv += ["--telemetry", str(ROOT / "release" / "benchmark" / "telemetry.jsonl")]
            if int(p["frames"]) > 0:
                argv += ["--max-frames", str(int(p["frames"]))]
            if p["record"]:
                argv += ["--save-video", str(out_dir / "annotated.mp4")]

            self.live = {"output": str(out_dir)}
            stamps = []

            def on_frame(image, info):
                self.publish(image)
                # The rate actually achieved over the last ten frames, camera
                # waits included - not one frame's own processing time.
                stamps.append(time.time())
                del stamps[:-11]
                fps = ((len(stamps) - 1) / (stamps[-1] - stamps[0])
                       if len(stamps) > 1 and stamps[-1] > stamps[0] else info["fps"])
                for d in info["detections"]:
                    if d["track_id"] >= 0:
                        self.track_ids.add(d["track_id"])
                states = {}
                for d in info["detections"]:
                    states[d["state"]] = states.get(d["state"], 0) + 1
                self.live = {
                    "output": str(out_dir),
                    "frame": info["frame"],
                    "fps": round(fps, 2),
                    "persons": info["persons"],
                    "tracks_so_far": len(self.track_ids),
                    "states": states,
                    "ego_motion": info["ego_motion"],
                    "confidences": [round(d["confidence"], 2) for d in info["detections"]],
                }

            self.summary = payload.main(argv, on_frame=on_frame, stop_event=self.stop_event)
        except SystemExit as exc:
            self.error = f"Payload exited: {exc}"
        except Exception as exc:  # noqa: BLE001
            self.error = f"{type(exc).__name__}: {exc}"
        finally:
            if hasattr(os, "sched_setaffinity"):
                os.sched_setaffinity(0, set(range(os.cpu_count() or 4)))
            self.mode = "idle"


SESSION = Session()


def parse_params(body):
    p = dict(DEFAULTS)
    p.update({k: v for k, v in body.items() if k in DEFAULTS})

    if p["model"] not in MODELS:
        raise ValueError("unknown model")
    if p["source"] not in ("camera", "clip"):
        raise ValueError("source must be camera or clip")
    p["camera"] = str(int(p["camera"]))
    p["conf"] = None if p["conf"] in (None, "") else min(max(float(p["conf"]), 0.01), 0.95)
    p["cores"] = min(max(int(p["cores"]), 1), 4)
    p["ego_scale"] = min(max(float(p["ego_scale"]), 0.25), 1.0)
    p["assoc_scale"] = min(max(float(p["assoc_scale"]), 1.0), 3.0)
    p["frames"] = max(int(p["frames"] or 0), 0)
    if not isinstance(p["imgsz"], str) or (p["imgsz"] != "native" and p["imgsz"].count("x") != 1):
        raise ValueError("imgsz must look like 320x416, or be native")
    p["record"] = bool(p["record"])
    return p


class Handler(BaseHTTPRequestHandler):
    def log_message(self, *args):
        pass

    def _json(self, data, status=200):
        body = json.dumps(data).encode()
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Cache-Control", "no-store")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):
        if self.path == "/":
            body = PAGE.encode()
            self.send_response(200)
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)
        elif self.path == "/status":
            self._json({
                "mode": SESSION.mode,
                "running": SESSION.running,
                "params": SESSION.params,
                "live": SESSION.live,
                "summary": SESSION.summary,
                "error": SESSION.error,
                "elapsed_s": round(time.time() - SESSION.started, 1) if SESSION.started and SESSION.running else None,
                "system": system_status(),
            })
        elif self.path == "/options":
            self._json({"models": {k: {"label": v["label"], "note": v["note"], "conf": v["conf"],
                                       "sizes": [s for s in v["sizes"]
                                                 if (ROOT / f"yolo26n_{s[0]}x{s[1]}.onnx").exists()
                                                 or s == v["imgsz"]]}
                                   for k, v in MODELS.items()},
                        "cameras": cameras(), "defaults": DEFAULTS,
                        "clip_available": (ROOT / "release" / "benchmark" / "clip.mp4").exists()})
        elif self.path.startswith("/stream.mjpg"):
            self.send_response(200)
            self.send_header("Content-Type", "multipart/x-mixed-replace; boundary=frame")
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            last = -1
            try:
                while True:
                    with SESSION.lock:
                        jpeg, jid = SESSION.jpeg, SESSION.jpeg_id
                    if jid != last:
                        last = jid
                        self.wfile.write(b"--frame\r\nContent-Type: image/jpeg\r\nContent-Length: "
                                         + str(len(jpeg)).encode() + b"\r\n\r\n" + jpeg + b"\r\n")
                    time.sleep(0.05)
            except (BrokenPipeError, ConnectionResetError, ConnectionAbortedError):
                pass
        else:
            self.send_error(404)

    def do_POST(self):
        length = int(self.headers.get("Content-Length") or 0)
        try:
            body = json.loads(self.rfile.read(length) or b"{}")
        except json.JSONDecodeError:
            body = {}

        try:
            if self.path == "/start":
                SESSION.start("run", parse_params(body))
            elif self.path == "/preview":
                SESSION.start("preview", parse_params(body))
            elif self.path == "/stop":
                SESSION.stop()
            else:
                self.send_error(404)
                return
            self._json({"ok": True})
        except (RuntimeError, ValueError, TypeError) as exc:
            self._json({"ok": False, "error": str(exc)}, 400)


PAGE = r"""<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Payload Test Console</title>
<style>
:root { --bg:#f4f5f7; --panel:#fff; --ink:#1d2330; --muted:#677084; --line:#dde1e8;
        --accent:#0f6fd6; --ok:#1d8a4a; --warn:#b26b00; --bad:#c62828; }
@media (prefers-color-scheme: dark) {
  :root { --bg:#14171d; --panel:#1d222b; --ink:#e6e9ef; --muted:#9aa3b5; --line:#2c333f;
          --accent:#5aa2ff; --ok:#4cc47e; --warn:#f0a63a; --bad:#ff6b6b; } }
* { box-sizing:border-box }
body { margin:0; background:var(--bg); color:var(--ink); font:14px/1.45 system-ui, sans-serif }
header { padding:14px 20px; border-bottom:1px solid var(--line); display:flex; gap:12px; align-items:baseline; flex-wrap:wrap }
header h1 { font-size:18px; margin:0 }
header .sub { color:var(--muted) }
main { display:grid; grid-template-columns: 320px 1fr; gap:16px; padding:16px 20px; max-width:1400px; margin:auto }
@media (max-width: 900px) { main { grid-template-columns: 1fr; padding:16px } }
.panel { background:var(--panel); border:1px solid var(--line); border-radius:10px; padding:14px }
.panel h2 { font-size:13px; text-transform:uppercase; letter-spacing:.04em; color:var(--muted); margin:0 0 10px }
label { display:block; font-weight:600; margin:10px 0 4px }
.hint { color:var(--muted); font-size:12px; margin-top:3px }
select, input[type=number] { width:100%; padding:7px 8px; border:1px solid var(--line); border-radius:6px; background:var(--bg); color:var(--ink); font:inherit }
.row { display:flex; gap:8px }
.row > * { flex:1 }
.buttons { display:flex; gap:8px; margin-top:16px; flex-wrap:wrap }
button { flex:1; padding:10px; border:0; border-radius:8px; font:600 14px system-ui; cursor:pointer; color:#fff; min-width:80px }
button.start { background:var(--ok) } button.stop { background:var(--bad) } button.prev { background:var(--accent) }
button:disabled { opacity:.45; cursor:default }
.video { background:#000; border-radius:10px; overflow:hidden; aspect-ratio:4/3; display:flex; align-items:center; justify-content:center }
.video img { width:100%; height:100%; object-fit:contain }
.stats { display:grid; grid-template-columns: repeat(auto-fit, minmax(130px,1fr)); gap:10px; margin-top:14px }
.stat { background:var(--panel); border:1px solid var(--line); border-radius:8px; padding:10px }
.stat .k { color:var(--muted); font-size:12px } .stat .v { font-size:20px; font-weight:700; font-variant-numeric:tabular-nums }
.badge { display:inline-block; padding:2px 8px; border-radius:99px; font-size:12px; font-weight:600; background:var(--line) }
.badge.ok { background:var(--ok); color:#fff } .badge.warn { background:var(--warn); color:#fff } .badge.bad { background:var(--bad); color:#fff }
.msg { margin-top:12px; padding:10px; border-radius:8px; display:none }
.msg.err { display:block; background:color-mix(in srgb, var(--bad) 15%, transparent); color:var(--bad) }
pre { white-space:pre-wrap; font-size:12px; background:var(--bg); padding:10px; border-radius:6px; max-height:260px; overflow:auto }
</style>
</head>
<body>
<header>
  <h1>Payload Test Console</h1>
  <span class="sub">Raspberry Pi &middot; live detection through the real payload</span>
  <span id="mode" class="badge">idle</span>
</header>
<main>
  <section class="panel">
    <h2>Test settings</h2>
    <label for="model">Model</label>
    <select id="model"></select>
    <div class="hint" id="modelnote"></div>

    <label for="imgsz">Detector input size</label>
    <select id="imgsz"></select>
    <div class="hint">Smaller is faster. 416 x 320 is about 2x faster than 640 x 480 on the Pi and finds people as well at webcam distance.</div>

    <label for="source">Input</label>
    <select id="source"><option value="camera">Live camera</option><option value="clip">Recorded thermal clip (benchmark)</option></select>

    <label for="camera">Camera</label>
    <select id="camera"></select>

    <label for="conf">Confidence threshold</label>
    <input id="conf" type="number" min="0.01" max="0.95" step="0.01">
    <div class="hint">Lower finds more people and more false alarms.</div>

    <div class="row">
      <div><label for="cores">CPU cores</label>
        <select id="cores"><option>1</option><option selected>2</option><option>3</option><option>4</option></select></div>
      <div><label for="frames">Frames</label>
        <input id="frames" type="number" min="0" step="10" value="0"></div>
    </div>
    <div class="hint">Use 2 cores on laptop USB power; 4 needs a 5.1 V, 3 A supply. Frames 0 = run until Stop.</div>

    <div class="row">
      <div><label for="ego_scale">Motion scale</label>
        <select id="ego_scale"><option value="1.0">1.0 (full)</option><option value="0.5">0.5 (faster)</option></select></div>
      <div><label for="assoc_scale">Association</label>
        <select id="assoc_scale"><option value="1.0">1.0 (default)</option><option value="1.5">1.5</option><option value="2.0">2.0 (low FPS)</option></select></div>
    </div>

    <label><input id="record" type="checkbox"> Save annotated video on the Pi</label>

    <div class="buttons">
      <button class="prev" id="preview">Preview</button>
      <button class="start" id="start">Start test</button>
      <button class="stop" id="stop" disabled>Stop</button>
    </div>
    <div class="msg" id="msg"></div>
  </section>

  <section>
    <div class="video"><img id="video" src="/stream.mjpg" alt="Camera view with detections"></div>
    <div class="stats">
      <div class="stat"><div class="k">Frame rate</div><div class="v" id="s_fps">-</div></div>
      <div class="stat"><div class="k">People now</div><div class="v" id="s_persons">-</div></div>
      <div class="stat"><div class="k">Tracks so far</div><div class="v" id="s_tracks">-</div></div>
      <div class="stat"><div class="k">Confidence</div><div class="v" id="s_conf">-</div></div>
      <div class="stat"><div class="k">Motion estimate</div><div class="v" id="s_ego">-</div></div>
      <div class="stat"><div class="k">Elapsed</div><div class="v" id="s_elapsed">-</div></div>
      <div class="stat"><div class="k">CPU temperature</div><div class="v" id="s_temp">-</div></div>
      <div class="stat"><div class="k">Power</div><div class="v" id="s_power">-</div></div>
    </div>
    <div class="panel" style="margin-top:14px" id="summarybox" hidden>
      <h2>Last run</h2>
      <pre id="summary"></pre>
    </div>
  </section>
</main>
<script>
const $ = id => document.getElementById(id);
let models = {};

function params() {
  return { model: $('model').value, source: $('source').value, camera: $('camera').value,
           conf: $('conf').value, cores: +$('cores').value, frames: +$('frames').value || 0,
           ego_scale: +$('ego_scale').value, assoc_scale: +$('assoc_scale').value,
           imgsz: $('imgsz').value || '480x640',
           record: $('record').checked };
}

async function post(path, body) {
  const r = await fetch(path, { method: 'POST', headers: {'Content-Type': 'application/json'},
                                body: JSON.stringify(body || {}) });
  const j = await r.json();
  if (!j.ok) showError(j.error); else showError(null);
}

function showError(text) {
  const m = $('msg'); m.textContent = text || ''; m.className = text ? 'msg err' : 'msg';
}

async function load() {
  const o = await (await fetch('/options')).json();
  models = o.models;
  $('model').innerHTML = Object.entries(models).map(([k, v]) => `<option value="${k}">${v.label}</option>`).join('');
  $('camera').innerHTML = o.cameras.map(c => `<option value="${c.index}">${c.name} (video${c.index})</option>`).join('');
  if (!o.clip_available) $('source').querySelector('[value=clip]').disabled = true;
  onModel();
}

function onModel() {
  const m = models[$('model').value];
  $('modelnote').textContent = m.note;
  $('conf').value = m.conf;
  const sizes = m.sizes || [];
  $('imgsz').innerHTML = sizes.length
    ? sizes.map(s => `<option value="${s[0]}x${s[1]}">${s[1]} x ${s[0]}</option>`).join('')
    : '<option value="native">native (fixed)</option>';
  $('imgsz').disabled = !sizes.length;
  if (sizes.length) $('imgsz').value = sizes[0][0] + 'x' + sizes[0][1];
}

$('model').addEventListener('change', onModel);
$('source').addEventListener('change', () => {
  if ($('source').value === 'clip') { $('model').value = 'thermal'; onModel(); }
});
$('start').onclick = () => post('/start', params());
$('preview').onclick = () => post('/preview', params());
$('stop').onclick = () => post('/stop');

async function poll() {
  try {
    const s = await (await fetch('/status')).json();
    const busy = s.running;
    $('mode').textContent = busy ? (s.mode === 'preview' ? 'preview' : 'running') : 'idle';
    $('mode').className = 'badge ' + (busy ? (s.mode === 'preview' ? '' : 'ok') : '');
    $('start').disabled = busy; $('preview').disabled = busy; $('stop').disabled = !busy;
    const L = s.live || {};
    $('s_fps').textContent = L.fps != null ? L.fps.toFixed(1) : '-';
    $('s_persons').textContent = L.persons ?? '-';
    $('s_tracks').textContent = L.tracks_so_far ?? '-';
    $('s_conf').textContent = L.confidences && L.confidences.length ? Math.round(Math.max(...L.confidences) * 100) + '%' : '-';
    $('s_ego').textContent = L.ego_motion ?? '-';
    $('s_elapsed').textContent = s.elapsed_s != null ? s.elapsed_s.toFixed(0) + ' s' : '-';
    const sys = s.system || {};
    $('s_temp').textContent = sys.temperature_c != null ? sys.temperature_c.toFixed(1) + ' °C' : '-';
    const flags = sys.throttle_flags || [];
    $('s_power').textContent = sys.throttled == null ? '-' : (flags.length ? '⚠ ' + flags.length + ' flag' + (flags.length > 1 ? 's' : '') : 'OK');
    $('s_power').title = flags.join('\n');
    $('s_power').style.color = flags.length ? 'var(--bad)' : 'var(--ok)';
    if (s.error) showError(s.error);
    if (s.summary && !busy) {
      $('summarybox').hidden = false;
      const keep = ['frames','elapsed_s','pipeline_fps','frame_ms_median','frame_ms_p95','detect_ms_median','unique_tracks','frame_errors','ego_motion_status'];
      $('summary').textContent = keep.filter(k => k in s.summary).map(k => k.padEnd(18) + ' ' + JSON.stringify(s.summary[k])).join('\n')
        + (L.output ? '\n\nsaved on the Pi: ' + L.output : '');
    }
  } catch (e) { $('mode').textContent = 'disconnected'; $('mode').className = 'badge bad'; }
  setTimeout(poll, 1000);
}

load(); poll();
</script>
</body>
</html>
"""


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--host", default="127.0.0.1",
                        help="127.0.0.1 (default) for use through an SSH tunnel")
    parser.add_argument("--port", type=int, default=8080)
    args = parser.parse_args()

    server = ThreadingHTTPServer((args.host, args.port), Handler)
    server.daemon_threads = True
    print(f"Payload test console on http://{args.host}:{args.port}")

    try:
        server.serve_forever()
    except KeyboardInterrupt:
        SESSION.stop()


if __name__ == "__main__":
    main()
