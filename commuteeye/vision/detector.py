"""Stage 1 of the CommuteEye pipeline: person detection, tracking, velocity.

Runs pretrained YOLOv8n on each frame restricted to the COCO ``person`` class,
maintains identities across frames with Ultralytics' built-in ByteTrack, and
derives a smoothed velocity vector per track from its recent position history.
Velocity is the primary signal for the ``running_to_catch`` intent, so it is
computed here once and carried on :class:`TrackedPerson` for later stages.

All geometry is in pixel space; the intent classifier normalises speeds by
frame height so behaviour is resolution-independent.
"""

from __future__ import annotations

import logging
import math
from collections import deque
from dataclasses import dataclass, field
from typing import Deque, Dict, List, Optional, Tuple

import numpy as np
from ultralytics import YOLO

from commuteeye.vision.capture import Frame

logger = logging.getLogger(__name__)

# COCO class id for "person" — the only class this stage detects.
_PERSON_CLASS_ID = 0

# Position history window used for velocity estimation. At ~30 fps, 10 samples
# spans ~0.3 s: long enough to smooth detector jitter, short enough to react
# to someone breaking into a run within a fraction of a second.
_HISTORY_SIZE = 10

# Tracks not seen for this many consecutive frames are dropped so their stale
# history cannot pollute a reused ByteTrack id.
_TRACK_EXPIRY_FRAMES = 60


@dataclass(frozen=True)
class TrackedPerson:
    """One tracked person in the current frame, with motion state.

    Attributes:
        track_id: Stable ByteTrack identity across frames.
        bbox: Bounding box ``(x1, y1, x2, y2)`` in pixels.
        confidence: Detector confidence in ``[0, 1]``.
        velocity: Smoothed ``(vx, vy)`` of the bbox centroid in pixels/second.
            Positive ``vy`` points down-image (OpenCV convention).
        speed: Magnitude of ``velocity`` in pixels/second.
        heading_degrees: Direction of motion, 0° = right, 90° = down-image,
            or ``None`` while the track is too new to estimate motion.
        age_frames: Number of frames this identity has existed — young tracks
            have unreliable velocity and are ignored by the intent stage.
    """

    track_id: int
    bbox: Tuple[float, float, float, float]
    confidence: float
    velocity: Tuple[float, float]
    speed: float
    heading_degrees: Optional[float]
    age_frames: int

    @property
    def centroid(self) -> Tuple[float, float]:
        x1, y1, x2, y2 = self.bbox
        return ((x1 + x2) / 2.0, (y1 + y2) / 2.0)

    @property
    def bbox_height(self) -> float:
        return self.bbox[3] - self.bbox[1]

    @property
    def bbox_width(self) -> float:
        return self.bbox[2] - self.bbox[0]


@dataclass
class _TrackState:
    """Internal per-identity history used for velocity estimation."""

    # (timestamp, cx, cy) samples, newest last.
    positions: Deque[Tuple[float, float, float]] = field(
        default_factory=lambda: deque(maxlen=_HISTORY_SIZE)
    )
    age_frames: int = 0
    last_seen_frame: int = 0


class PersonDetector:
    """YOLOv8n + ByteTrack person detector with per-track velocity estimation.

    One instance owns the model and all tracking state; call :meth:`process`
    once per frame in capture order (ByteTrack and the velocity window both
    assume temporal continuity).
    """

    def __init__(
        self,
        model_path: str = "yolov8n.pt",
        *,
        confidence_threshold: float = 0.35,
        device: Optional[str] = None,
    ) -> None:
        """
        Args:
            model_path: Ultralytics model weights; the default downloads the
                pretrained nano checkpoint on first use.
            confidence_threshold: Minimum detection confidence. 0.35 keeps
                partially occluded people (behind shelter seating) while
                rejecting most background false positives.
            device: Torch device override (e.g. ``"cuda:0"``); ``None`` lets
                Ultralytics auto-select. On the Jetson target this becomes
                the TensorRT-backed GPU device.
        """
        self._model = YOLO(model_path)
        self._confidence_threshold = confidence_threshold
        self._device = device
        self._tracks: Dict[int, _TrackState] = {}
        self._frame_count = 0
        logger.info(
            "PersonDetector ready (model=%s, conf=%.2f, device=%s)",
            model_path, confidence_threshold, device or "auto",
        )

    # ------------------------------------------------------------------ #
    # Public API
    # ------------------------------------------------------------------ #

    def process(self, frame: Frame) -> List[TrackedPerson]:
        """Detect and track people in ``frame``, returning current tracks."""
        self._frame_count += 1

        results = self._model.track(
            frame.image,
            classes=[_PERSON_CLASS_ID],
            conf=self._confidence_threshold,
            persist=True,          # keep tracker state across calls
            tracker="bytetrack.yaml",
            device=self._device,
            verbose=False,
        )

        people = self._extract_tracks(results, frame.timestamp)
        self._expire_stale_tracks()
        return people

    def reset(self) -> None:
        """Clear all tracking state (e.g. when switching video sources)."""
        self._tracks.clear()
        self._frame_count = 0

    # ------------------------------------------------------------------ #
    # Internals
    # ------------------------------------------------------------------ #

    def _extract_tracks(self, results: list, timestamp: float) -> List[TrackedPerson]:
        people: List[TrackedPerson] = []
        boxes = results[0].boxes if results else None
        if boxes is None or boxes.id is None:
            # No confirmed tracks this frame (ByteTrack withholds ids for
            # brand-new, unconfirmed detections).
            return people

        xyxy = boxes.xyxy.cpu().numpy()
        confidences = boxes.conf.cpu().numpy()
        track_ids = boxes.id.cpu().numpy().astype(int)

        for bbox, confidence, track_id in zip(xyxy, confidences, track_ids):
            x1, y1, x2, y2 = (float(v) for v in bbox)
            cx, cy = (x1 + x2) / 2.0, (y1 + y2) / 2.0

            state = self._tracks.setdefault(int(track_id), _TrackState())
            state.positions.append((timestamp, cx, cy))
            state.age_frames += 1
            state.last_seen_frame = self._frame_count

            velocity = self._estimate_velocity(state)
            speed = math.hypot(*velocity)
            heading = (
                math.degrees(math.atan2(velocity[1], velocity[0])) % 360.0
                if speed > 1e-6
                else None
            )

            people.append(
                TrackedPerson(
                    track_id=int(track_id),
                    bbox=(x1, y1, x2, y2),
                    confidence=float(confidence),
                    velocity=velocity,
                    speed=speed,
                    heading_degrees=heading,
                    age_frames=state.age_frames,
                )
            )
        return people

    @staticmethod
    def _estimate_velocity(state: _TrackState) -> Tuple[float, float]:
        """Least-squares velocity fit over the track's position window.

        A linear fit over up to ``_HISTORY_SIZE`` samples is far more robust
        to single-frame bbox jitter than differencing the last two positions,
        which at 30 fps would amplify a 2 px jitter into ~60 px/s of noise.
        """
        samples = state.positions
        if len(samples) < 3:
            return (0.0, 0.0)

        times = np.array([s[0] for s in samples])
        xs = np.array([s[1] for s in samples])
        ys = np.array([s[2] for s in samples])

        elapsed = times[-1] - times[0]
        if elapsed <= 1e-6:
            return (0.0, 0.0)

        # Slope of position vs. time = velocity component.
        t_centered = times - times.mean()
        denom = float(np.dot(t_centered, t_centered))
        if denom <= 1e-12:
            return (0.0, 0.0)
        vx = float(np.dot(t_centered, xs - xs.mean()) / denom)
        vy = float(np.dot(t_centered, ys - ys.mean()) / denom)
        return (vx, vy)

    def _expire_stale_tracks(self) -> None:
        stale = [
            track_id
            for track_id, state in self._tracks.items()
            if self._frame_count - state.last_seen_frame > _TRACK_EXPIRY_FRAMES
        ]
        for track_id in stale:
            del self._tracks[track_id]
        if stale:
            logger.debug("Expired %d stale tracks: %s", len(stale), stale)
