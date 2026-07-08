# CommuteEye — Software Prototype

Edge-AI passenger intent detection for urban transit, running entirely in
software: a webcam (or video file) stands in for the bus-stop HDR camera, and
a local web dashboard simulates the in-cabin ESP32 display + piezo buzzer.

The vision pipeline detects people, tracks them with stable IDs, estimates
their pose, and classifies passenger intent:

| Intent | Trigger | Cabin alert |
| :--- | :--- | :--- |
| `running_to_catch` | High speed + forward torso lean | Orange frame, double beep |
| `flagging_down` | Wrist held above the shoulder line | Red frame, double beep |
| `mobility_boarding` | Mobility-device silhouette at slow/stationary pace | Blue accessibility frame, triple beep |
| `normal` | Baseline | Card clears |

## Project layout

```
commuteeye/
  vision/         capture.py, detector.py (YOLOv8n + ByteTrack),
                  posture.py (YOLOv8n-pose features), intent.py (classifier)
  telemetry/      events.py (IntentEvent schema + thread-safe EventBus)
  cabin_ui/       server.py (Flask + SSE), static/index.html (dashboard)
  config.py       CLI arguments
  main.py         orchestrator
main.py           root launcher
requirements.txt
```

## Setup

Python 3.10+ required.

```bash
# 1. Create and activate a virtual environment
python -m venv .venv

# Windows (PowerShell)
.venv\Scripts\Activate.ps1
# macOS / Linux
source .venv/bin/activate

# 2. Install dependencies
pip install -r requirements.txt
```

The first run downloads the pretrained `yolov8n.pt` and `yolov8n-pose.pt`
weights automatically (~13 MB total).

## Run

```bash
# Live webcam demo (default)
python main.py --source webcam

# Reproducible run against a video file
python main.py --source path/to/bus_stop_clip.mp4

# Options
python main.py --help    # --source, --host, --port, --log-level
```

Then open the cabin dashboard at **http://127.0.0.1:5000** and click once on
the page to enable the alert buzzer (browsers require a user gesture before
audio can play).

Two windows work together:

* **CommuteEye Demo Feed** (OpenCV) — the bus-stop camera view with tracked
  boxes, track IDs, and live intent overlays. Press **`q`** here to quit.
* **Cabin Console** (browser) — the driver-facing dashboard receiving alert
  events over Server-Sent Events, one card per tracked passenger.

## Demo tips

* **Trigger `flagging_down`:** face the camera and hold one hand clearly
  above your shoulder for a second.
* **Trigger `running_to_catch`:** jog across or toward the camera with a
  visible forward lean.
* **Trigger `mobility_boarding`:** requires a seated, wide silhouette moving
  slowly (e.g. an office chair rolled across the view works surprisingly well).

## Notes

* All processing is local; no video ever leaves the machine — matching the
  privacy constraint of the proposed edge deployment.
* The `EventBus` in `telemetry/` is the seam where the real LTE/5G telemetry
  link would slot in; the vision code and cabin UI are already decoupled
  through it.
