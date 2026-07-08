# CommuteEye Software Prototype — Implementation Plan

## Context
`CommuteEyes.md` is a hardware/edge-AI proposal for an NUS IDEATE competition: cameras at bus stops detect passengers who are running to catch a bus, flagging it down, or waiting with a mobility device, and alert the bus captain via an in-cabin display/buzzer. The doc's Section 3 (the 3-step CV pipeline) is cut off mid-sentence, and the project directory has no code yet — this is a from-scratch build.

Since there's no Jetson/ESP32/camera rig available in this environment, the goal is a **software-only simulation** that proves the concept end-to-end: a live webcam feed → detection/tracking → posture analysis → intent classification → simulated telemetry → a local "in-cabin" dashboard that shows alerts and beeps, standing in for the ESP32 + TFT + piezo buzzer. This is demoable for the competition without physical hardware, and the vision/intent modules are written so they could later be ported onto a Jetson with minimal change.

## Proposed 3-stage pipeline (fills in the doc's cut-off design)
1. **Detection & Tracking** — detect people per frame, track them across frames, derive velocity vectors (speed + direction) from position history.
2. **Posture & Mobility Markers** — pose-estimate each tracked person; derive features like torso lean/stride (running gait), raised-arm (flagging), and a heuristic mobility-device marker (wheelchair/scooter silhouette).
3. **Intent Classification** — a lightweight rule-based classifier combines velocity + posture features into an event: `normal`, `running_to_catch`, `flagging_down`, or `mobility_boarding` (with confidence).

## Tech stack
- Python, OpenCV for capture/annotation
- Ultralytics YOLOv8n (detection) and YOLOv8n-pose (keypoints) — both pretrained, no training required for the prototype
- In-process pub/sub for telemetry (JSON event schema), simulating the low-latency M2M broadcast
- Flask + Server-Sent Events for the "cabin" dashboard; browser-side Web Audio beep simulates the piezo buzzer

## Project structure
```
commuteeye/
  vision/
    capture.py      # webcam or video-file source, selectable via CLI flag
    detector.py      # YOLOv8n detection + tracking, velocity vector computation
    posture.py       # YOLOv8n-pose keypoints -> posture/mobility features
    intent.py         # rule-based classifier -> IntentEvent
  telemetry/
    events.py         # IntentEvent schema + in-process event bus
  cabin_ui/
    server.py         # Flask app + SSE endpoint
    static/index.html  # alert cards + beep sound trigger
  main.py              # orchestrator wiring capture -> pipeline -> bus -> UI, plus annotated cv2 window
  config.py            # CLI args (--source webcam|<path>)
requirements.txt        # ultralytics, opencv-python, flask, numpy
README.md               # setup + run instructions
```

## Steps
1. Scaffold the directory structure above and `requirements.txt`.
2. Build `vision/capture.py`: a source abstraction that opens either the default webcam or a video file path (CLI flag `--source`).
3. Build `vision/detector.py`: run YOLOv8n per frame, track detections across frames (Ultralytics' built-in ByteTrack), and compute a rolling velocity vector (pixels/sec + direction) per track ID.
4. Build `vision/posture.py`: run YOLOv8n-pose on each tracked person's crop, derive posture features — arm-raise angle (flagging), torso lean/stride cadence (running), and a bounding-box-shape heuristic for mobility devices.
5. Build `vision/intent.py`: combine velocity + posture features into a rule-based classifier emitting `IntentEvent(track_id, intent_type, confidence, timestamp)`.
6. Build `telemetry/events.py`: define the JSON event schema and a simple in-process pub/sub bus decoupling the vision pipeline from the UI (stand-in for the LTE/5G broadcast link).
7. Build `cabin_ui/server.py` + `static/index.html`: Flask app streaming events over SSE; the page renders per-intent alert cards (distinct styling for accessibility/ramp alerts vs. flag-down) and plays a beep via Web Audio on each new alert.
8. Wire `main.py`: capture → detector → posture → intent → publish to bus → UI consumes; also show an annotated `cv2.imshow` window (boxes, track IDs, intent labels) for live demo visualization alongside the web dashboard.
9. Write `README.md` with setup (`pip install -r requirements.txt`) and run instructions (`python main.py --source webcam`, then open `http://localhost:5000`).

## Verification
- Run `python main.py --source webcam`, confirm the annotated OpenCV window opens and shows bounding boxes/track IDs.
- Open the dashboard in a browser; walk/run toward the camera and wave to trigger `running_to_catch` and `flagging_down` alerts, confirm cards appear and a beep plays.
- Re-run with `--source <video file path>` to confirm the file-input path also works, for reproducible testing without a live camera.
