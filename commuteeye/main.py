"""CommuteEye orchestrator: capture → detect/track → posture → intent → bus → UI.

Runs the full software prototype:

* the cabin dashboard (Flask + SSE) on a background daemon thread,
* the vision pipeline on the main thread (OpenCV windows must run on the
  main thread on most platforms),
* the :class:`EventBus` in between, so the two sides never block each other.

Press ``q`` in the demo-feed window to exit cleanly.
"""

from __future__ import annotations

import logging
import sys
import threading
import time
from pathlib import Path
from typing import Dict, List

import cv2

# Allow `python commuteeye/main.py` as well as `python -m commuteeye.main`.
if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from commuteeye.cabin_ui.server import run_server
from commuteeye.config import AppConfig, parse_args
from commuteeye.telemetry.events import (
    INTENT_FLAGGING,
    INTENT_MOBILITY,
    INTENT_NORMAL,
    INTENT_RUNNING,
    EventBus,
)
from commuteeye.vision.capture import CaptureError, Frame, VideoSource
from commuteeye.vision.detector import PersonDetector, TrackedPerson
from commuteeye.vision.intent import IntentClassifier
from commuteeye.vision.posture import PostureAnalyzer, PostureFeatures

logger = logging.getLogger("commuteeye.main")

_WINDOW_NAME = "CommuteEye Demo Feed"

# BGR overlay colours per intent state.
_INTENT_COLOURS = {
    INTENT_NORMAL: (80, 200, 80),      # green
    INTENT_RUNNING: (0, 150, 255),     # orange
    INTENT_FLAGGING: (60, 60, 255),    # red
    INTENT_MOBILITY: (255, 140, 0),    # blue
}

_INTENT_LABELS = {
    INTENT_NORMAL: "normal",
    INTENT_RUNNING: "RUNNING TO CATCH",
    INTENT_FLAGGING: "FLAGGING DOWN",
    INTENT_MOBILITY: "MOBILITY BOARDING",
}

# COCO-17 skeleton edges for pose rendering (keypoint index pairs).
_SKELETON_EDGES = (
    (0, 1), (0, 2), (1, 3), (2, 4),            # face
    (0, 5), (0, 6), (5, 6),                    # head-shoulders
    (5, 7), (7, 9), (6, 8), (8, 10),           # arms
    (5, 11), (6, 12), (11, 12),                # torso
    (11, 13), (13, 15), (12, 14), (14, 16),    # legs
)

# Keypoints below this confidence are not drawn (matches the posture stage).
_SKELETON_KP_CONF = 0.30


def _draw_skeleton(image, keypoints, colour) -> None:
    """Draw a COCO-17 skeleton: joints as dots, limbs as lines."""
    visible = {}
    for idx in range(keypoints.shape[0]):
        x, y, conf = keypoints[idx]
        if conf >= _SKELETON_KP_CONF:
            visible[idx] = (int(x), int(y))

    for a, b in _SKELETON_EDGES:
        if a in visible and b in visible:
            cv2.line(image, visible[a], visible[b], colour, 2, cv2.LINE_AA)
    for point in visible.values():
        cv2.circle(image, point, 3, (255, 255, 255), cv2.FILLED, cv2.LINE_AA)


def _annotate(
    frame: Frame,
    people: List[TrackedPerson],
    features_by_id: Dict[int, PostureFeatures],
    classifier: IntentClassifier,
    fps: float,
) -> None:
    """Draw tracked boxes, IDs, and active intent overlays in place."""
    image = frame.image

    for person in people:
        intent = classifier.current_intent(person.track_id)
        colour = _INTENT_COLOURS[intent]
        x1, y1, x2, y2 = (int(v) for v in person.bbox)
        thickness = 2 if intent == INTENT_NORMAL else 3
        cv2.rectangle(image, (x1, y1), (x2, y2), colour, thickness)

        label = f"ID {person.track_id}  {_INTENT_LABELS[intent]}"
        features = features_by_id.get(person.track_id)
        if features is not None and features.arm_raised:
            label += " [arm up]"
        if features is not None and features.keypoints is not None:
            _draw_skeleton(image, features.keypoints, colour)

        (text_w, text_h), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.55, 2)
        label_y = max(y1 - 8, text_h + 4)
        cv2.rectangle(
            image,
            (x1, label_y - text_h - 6),
            (x1 + text_w + 6, label_y + 4),
            colour,
            cv2.FILLED,
        )
        cv2.putText(
            image, label, (x1 + 3, label_y),
            cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 0, 0), 2, cv2.LINE_AA,
        )

    hud = f"CommuteEye  |  tracks: {len(people)}  |  {fps:.1f} fps  |  press 'q' to quit"
    cv2.putText(
        image, hud, (10, 24),
        cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2, cv2.LINE_AA,
    )


def _start_dashboard(bus: EventBus, config: AppConfig) -> threading.Thread:
    """Launch the cabin dashboard server on a daemon thread."""
    thread = threading.Thread(
        target=run_server,
        kwargs={"bus": bus, "host": config.host, "port": config.port},
        name="cabin-dashboard",
        daemon=True,
    )
    thread.start()
    return thread


def run(config: AppConfig) -> int:
    """Run the full pipeline until the source ends or the user quits."""
    bus = EventBus()
    _start_dashboard(bus, config)
    logger.info("Cabin dashboard: http://%s:%d", config.host, config.port)

    logger.info("Loading models (first run downloads pretrained weights)...")
    detector = PersonDetector()
    posture = PostureAnalyzer()
    classifier = IntentClassifier()

    fps = 0.0
    last_frame_time = time.monotonic()

    try:
        with VideoSource.open(config.source) as source:
            for frame in source:
                people = detector.process(frame)
                features_by_id = posture.analyze(frame, people)
                events = classifier.classify(people, features_by_id, time.time())
                for event in events:
                    bus.publish(event)

                now = time.monotonic()
                delta = now - last_frame_time
                last_frame_time = now
                if delta > 1e-6:
                    # Exponential smoothing keeps the HUD readable.
                    fps = 0.9 * fps + 0.1 * (1.0 / delta) if fps else 1.0 / delta

                _annotate(frame, people, features_by_id, classifier, fps)
                cv2.imshow(_WINDOW_NAME, frame.image)

                if cv2.waitKey(1) & 0xFF == ord("q"):
                    logger.info("Quit requested from demo window")
                    break
    except CaptureError as exc:
        logger.error("Capture failed: %s", exc)
        return 1
    except KeyboardInterrupt:
        logger.info("Interrupted — shutting down")
    finally:
        cv2.destroyAllWindows()
        bus.close(wait=False)

    return 0


def main(argv: list[str] | None = None) -> int:
    config = parse_args(argv)
    logging.basicConfig(
        level=getattr(logging, config.log_level),
        format="%(asctime)s %(levelname)-7s %(name)s: %(message)s",
    )
    # Werkzeug logs every SSE heartbeat request at INFO — keep it quiet.
    logging.getLogger("werkzeug").setLevel(logging.WARNING)
    return run(config)


if __name__ == "__main__":
    raise SystemExit(main())
