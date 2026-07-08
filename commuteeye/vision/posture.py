"""Stage 2 of the CommuteEye pipeline: posture and mobility-marker features.

Runs pretrained YOLOv8n-pose once per frame and associates its skeletons with
the ByteTrack identities from Stage 1 by bounding-box IoU. Full-frame pose
inference (rather than per-crop) is deliberate: it costs one forward pass
regardless of crowd size and keeps the surrounding context the pose model was
trained on, whereas tight crops truncate limbs mid-gesture — exactly the
frames we care about.

Per tracked person, this stage derives:

* **Arm-raise** (flagging-down signal): whether either wrist keypoint sits
  significantly above the shoulder line, with the margin normalised by torso
  height so it is distance-invariant.
* **Torso lean** (running signal): angle of the mid-shoulder→mid-hip line
  from true vertical.
* **Stride activity** (running signal): coefficient of variation of bbox
  width over a rolling 5-frame window — swinging arms/legs make the box
  width oscillate, a cheap proxy for gait cadence.
* **Mobility-device profile**: a persistently square bbox aspect ratio
  combined with slow, consistent motion matches the seated silhouette of a
  wheelchair or mobility-scooter user.

All features degrade gracefully: any keypoint below the confidence floor is
treated as missing and dependent features come back ``None``/``False``.
"""

from __future__ import annotations

import logging
import math
from collections import deque
from dataclasses import dataclass, field
from typing import Deque, Dict, List, Optional, Sequence, Tuple

import numpy as np
from ultralytics import YOLO

from commuteeye.vision.capture import Frame
from commuteeye.vision.detector import TrackedPerson

logger = logging.getLogger(__name__)

# COCO-17 keypoint indices used by this stage.
_KP_LEFT_SHOULDER = 5
_KP_RIGHT_SHOULDER = 6
_KP_LEFT_WRIST = 9
_KP_RIGHT_WRIST = 10
_KP_LEFT_HIP = 11
_KP_RIGHT_HIP = 12

# Keypoints below this confidence are treated as unobserved.
_KEYPOINT_CONF_THRESHOLD = 0.30

# Minimum IoU for a pose skeleton to be matched to a Stage-1 track.
_POSE_MATCH_IOU = 0.30

# A wrist counts as "raised" when it is above the shoulder line by at least
# this fraction of torso height (OpenCV y grows downward, so above = smaller y).
_ARM_RAISE_MARGIN_FRACTION = 0.20

# Rolling window sizes (frames).
_STRIDE_WINDOW = 5           # bbox-width fluctuation for gait proxy
_MOBILITY_WINDOW = 15        # aspect ratio + speed persistence (~0.5 s @ 30 fps)

# Mobility-device heuristic thresholds.
_MOBILITY_ASPECT_RATIO = 0.85       # width/height above this reads as "seated"
_MOBILITY_MAX_NORM_SPEED = 0.60     # bbox-heights per second — slow approach
_MOBILITY_MIN_SAMPLES = 8           # frames of evidence before flagging

# Per-track state older than this (frames unseen) is discarded.
_STATE_EXPIRY_FRAMES = 60

# A bbox within this many pixels of a frame edge is treated as clipped: the
# body is partially out of view, so its silhouette aspect ratio is
# meaningless. Clipped frames contribute no mobility evidence — otherwise a
# person standing close to the camera (legs cut off → square box, low speed)
# is indistinguishable from a wheelchair silhouette and falsely flags.
_EDGE_CLIP_MARGIN_PX = 8


@dataclass(frozen=True)
class PostureFeatures:
    """Posture and mobility features for one tracked person in one frame.

    Attributes:
        track_id: Stage-1 track identity these features belong to.
        pose_detected: Whether a skeleton was matched to this track. When
            False, all keypoint-derived fields hold their null defaults and
            only the bbox-derived features (aspect ratio, stride, mobility)
            are meaningful.
        arm_raised: Either wrist confidently above the shoulder line.
        arm_raise_margin: How far above, as a fraction of torso height
            (0.0 when not raised or unobservable). Larger = more emphatic wave.
        torso_lean_degrees: Absolute lean of the shoulder→hip axis from
            vertical, or ``None`` if the torso keypoints were not visible.
        stride_activity: Coefficient of variation of bbox width over the
            rolling window; ~0 when standing still, rises with gait motion.
        aspect_ratio: Current bbox width/height.
        mobility_profile: True when the rolling evidence matches the
            mobility-device heuristic.
        mobility_score: Strength of that evidence in ``[0, 1]``.
        keypoints: Raw ``(17, 3)`` COCO keypoint array ``(x, y, confidence)``
            for skeleton rendering, or ``None`` when no pose was matched.
    """

    track_id: int
    pose_detected: bool
    arm_raised: bool = False
    arm_raise_margin: float = 0.0
    torso_lean_degrees: Optional[float] = None
    stride_activity: float = 0.0
    aspect_ratio: float = 0.0
    mobility_profile: bool = False
    mobility_score: float = 0.0
    keypoints: Optional[np.ndarray] = field(default=None, repr=False, compare=False)


@dataclass
class _TrackPostureState:
    """Rolling per-identity evidence windows."""

    bbox_widths: Deque[float] = field(default_factory=lambda: deque(maxlen=_STRIDE_WINDOW))
    aspect_ratios: Deque[float] = field(default_factory=lambda: deque(maxlen=_MOBILITY_WINDOW))
    norm_speeds: Deque[float] = field(default_factory=lambda: deque(maxlen=_MOBILITY_WINDOW))
    last_seen_frame: int = 0


def _ramp(value: float, low: float, high: float) -> float:
    """Linear 0→1 ramp of ``value`` across ``[low, high]``, clamped."""
    if high <= low:
        return 1.0 if value >= high else 0.0
    return float(min(1.0, max(0.0, (value - low) / (high - low))))


def _iou(a: Sequence[float], b: Sequence[float]) -> float:
    """Intersection-over-union of two ``(x1, y1, x2, y2)`` boxes."""
    ix1, iy1 = max(a[0], b[0]), max(a[1], b[1])
    ix2, iy2 = min(a[2], b[2]), min(a[3], b[3])
    inter = max(0.0, ix2 - ix1) * max(0.0, iy2 - iy1)
    if inter <= 0.0:
        return 0.0
    area_a = max(0.0, a[2] - a[0]) * max(0.0, a[3] - a[1])
    area_b = max(0.0, b[2] - b[0]) * max(0.0, b[3] - b[1])
    union = area_a + area_b - inter
    return inter / union if union > 0.0 else 0.0


class PostureAnalyzer:
    """YOLOv8n-pose feature extractor keyed by Stage-1 track identity.

    Call :meth:`analyze` once per frame, after :meth:`PersonDetector.process`,
    passing the same frame and the tracks it returned.
    """

    def __init__(
        self,
        model_path: str = "yolov8n-pose.pt",
        *,
        confidence_threshold: float = 0.30,
        device: Optional[str] = None,
    ) -> None:
        self._model = YOLO(model_path)
        self._confidence_threshold = confidence_threshold
        self._device = device
        self._states: Dict[int, _TrackPostureState] = {}
        self._frame_count = 0
        logger.info(
            "PostureAnalyzer ready (model=%s, conf=%.2f, device=%s)",
            model_path, confidence_threshold, device or "auto",
        )

    # ------------------------------------------------------------------ #
    # Public API
    # ------------------------------------------------------------------ #

    def analyze(
        self, frame: Frame, people: List[TrackedPerson]
    ) -> Dict[int, PostureFeatures]:
        """Extract posture features for every tracked person in ``frame``.

        Returns a mapping of ``track_id`` → :class:`PostureFeatures`
        containing an entry for **every** input track, whether or not a
        skeleton could be matched to it.
        """
        self._frame_count += 1
        if not people:
            self._expire_stale_states()
            return {}

        keypoints_by_box = self._run_pose(frame)
        features: Dict[int, PostureFeatures] = {}

        for person in people:
            state = self._states.setdefault(person.track_id, _TrackPostureState())
            state.last_seen_frame = self._frame_count
            self._update_rolling_state(state, person, frame)

            keypoints = self._match_skeleton(person.bbox, keypoints_by_box)
            features[person.track_id] = self._build_features(person, state, keypoints)

        self._expire_stale_states()
        return features

    def reset(self) -> None:
        """Clear all rolling per-track state."""
        self._states.clear()
        self._frame_count = 0

    # ------------------------------------------------------------------ #
    # Pose inference and association
    # ------------------------------------------------------------------ #

    def _run_pose(self, frame: Frame) -> List[Tuple[Tuple[float, ...], np.ndarray]]:
        """Run pose on the full frame.

        Returns a list of ``(bbox, keypoints)`` pairs where ``keypoints`` is
        a ``(17, 3)`` array of ``(x, y, confidence)`` rows.
        """
        results = self._model.predict(
            frame.image,
            conf=self._confidence_threshold,
            device=self._device,
            verbose=False,
        )
        detections: List[Tuple[Tuple[float, ...], np.ndarray]] = []
        if not results:
            return detections

        result = results[0]
        if result.keypoints is None or result.boxes is None or len(result.boxes) == 0:
            return detections

        boxes = result.boxes.xyxy.cpu().numpy()
        kp_data = result.keypoints.data.cpu().numpy()  # (n, 17, 3)

        for bbox, keypoints in zip(boxes, kp_data):
            if keypoints.shape[0] < 17:  # malformed detection — skip defensively
                continue
            detections.append((tuple(float(v) for v in bbox), keypoints))
        return detections

    @staticmethod
    def _match_skeleton(
        track_bbox: Sequence[float],
        candidates: List[Tuple[Tuple[float, ...], np.ndarray]],
    ) -> Optional[np.ndarray]:
        """Greedy best-IoU association of a pose skeleton to a track bbox."""
        best_iou = _POSE_MATCH_IOU
        best_keypoints: Optional[np.ndarray] = None
        for pose_bbox, keypoints in candidates:
            overlap = _iou(track_bbox, pose_bbox)
            if overlap > best_iou:
                best_iou = overlap
                best_keypoints = keypoints
        return best_keypoints

    # ------------------------------------------------------------------ #
    # Feature computation
    # ------------------------------------------------------------------ #

    def _build_features(
        self,
        person: TrackedPerson,
        state: _TrackPostureState,
        keypoints: Optional[np.ndarray],
    ) -> PostureFeatures:
        stride_activity = self._stride_activity(state)
        aspect_ratio = self._aspect_ratio(person)
        mobility_score = self._mobility_score(state)
        mobility_profile = mobility_score >= 0.5

        if keypoints is None:
            return PostureFeatures(
                track_id=person.track_id,
                pose_detected=False,
                stride_activity=stride_activity,
                aspect_ratio=aspect_ratio,
                mobility_profile=mobility_profile,
                mobility_score=mobility_score,
            )

        arm_raised, arm_margin = self._arm_raise(keypoints, person)
        torso_lean = self._torso_lean(keypoints)

        return PostureFeatures(
            track_id=person.track_id,
            pose_detected=True,
            arm_raised=arm_raised,
            arm_raise_margin=arm_margin,
            torso_lean_degrees=torso_lean,
            stride_activity=stride_activity,
            aspect_ratio=aspect_ratio,
            mobility_profile=mobility_profile,
            mobility_score=mobility_score,
            keypoints=keypoints,
        )

    @staticmethod
    def _point(keypoints: np.ndarray, index: int) -> Optional[Tuple[float, float]]:
        """Return ``(x, y)`` for a keypoint, or ``None`` if unobserved."""
        x, y, conf = keypoints[index]
        if conf < _KEYPOINT_CONF_THRESHOLD:
            return None
        return (float(x), float(y))

    @classmethod
    def _midpoint(
        cls, keypoints: np.ndarray, index_a: int, index_b: int
    ) -> Optional[Tuple[float, float]]:
        """Midpoint of two keypoints; falls back to whichever one is visible."""
        a = cls._point(keypoints, index_a)
        b = cls._point(keypoints, index_b)
        if a is not None and b is not None:
            return ((a[0] + b[0]) / 2.0, (a[1] + b[1]) / 2.0)
        return a if a is not None else b

    def _arm_raise(
        self, keypoints: np.ndarray, person: TrackedPerson
    ) -> Tuple[bool, float]:
        """Wrist-above-shoulder test, margin-normalised by torso height.

        The shoulder line is the mean y of the visible shoulders; each visible
        wrist is compared against it. Normalising the required margin by torso
        height makes the test hold both for someone near the camera and at the
        back of the shelter. When torso height is unobservable, a fraction of
        bbox height is used as the scale reference instead.
        """
        shoulders = self._midpoint(keypoints, _KP_LEFT_SHOULDER, _KP_RIGHT_SHOULDER)
        if shoulders is None:
            return (False, 0.0)

        hips = self._midpoint(keypoints, _KP_LEFT_HIP, _KP_RIGHT_HIP)
        if hips is not None and (hips[1] - shoulders[1]) > 1e-3:
            reference_height = hips[1] - shoulders[1]
        else:
            reference_height = person.bbox_height * 0.35
        if reference_height <= 1e-3:
            return (False, 0.0)

        best_margin = 0.0
        for wrist_index in (_KP_LEFT_WRIST, _KP_RIGHT_WRIST):
            wrist = self._point(keypoints, wrist_index)
            if wrist is None:
                continue
            # y decreases upward: a raised wrist has smaller y than the shoulders.
            elevation = (shoulders[1] - wrist[1]) / reference_height
            best_margin = max(best_margin, elevation)

        raised = best_margin >= _ARM_RAISE_MARGIN_FRACTION
        return (raised, best_margin if raised else 0.0)

    def _torso_lean(self, keypoints: np.ndarray) -> Optional[float]:
        """Absolute angle of the mid-shoulder→mid-hip line from vertical."""
        shoulders = self._midpoint(keypoints, _KP_LEFT_SHOULDER, _KP_RIGHT_SHOULDER)
        hips = self._midpoint(keypoints, _KP_LEFT_HIP, _KP_RIGHT_HIP)
        if shoulders is None or hips is None:
            return None

        dx = hips[0] - shoulders[0]
        dy = hips[1] - shoulders[1]  # positive when hips are below shoulders
        if abs(dx) < 1e-6 and abs(dy) < 1e-6:
            return None
        # atan2(dx, dy) measures deviation from the downward vertical axis, so
        # an upright torso gives 0° regardless of position in the frame.
        return abs(math.degrees(math.atan2(dx, dy)))

    # ------------------------------------------------------------------ #
    # Rolling bbox-based features
    # ------------------------------------------------------------------ #

    @staticmethod
    def _aspect_ratio(person: TrackedPerson) -> float:
        height = person.bbox_height
        if height <= 1e-3:
            return 0.0
        return person.bbox_width / height

    def _update_rolling_state(
        self, state: _TrackPostureState, person: TrackedPerson, frame: Frame
    ) -> None:
        state.bbox_widths.append(person.bbox_width)
        # Only unclipped boxes contribute silhouette evidence: a clipped body
        # produces a square-ish box regardless of what the person looks like.
        if not self._is_clipped(person, frame):
            state.aspect_ratios.append(self._aspect_ratio(person))
            height = person.bbox_height
            state.norm_speeds.append(person.speed / height if height > 1e-3 else 0.0)

    @staticmethod
    def _is_clipped(person: TrackedPerson, frame: Frame) -> bool:
        x1, y1, x2, y2 = person.bbox
        return (
            x1 <= _EDGE_CLIP_MARGIN_PX
            or y1 <= _EDGE_CLIP_MARGIN_PX
            or x2 >= frame.width - _EDGE_CLIP_MARGIN_PX
            or y2 >= frame.height - _EDGE_CLIP_MARGIN_PX
        )

    @staticmethod
    def _stride_activity(state: _TrackPostureState) -> float:
        """Coefficient of variation of bbox width over the stride window."""
        widths = state.bbox_widths
        if len(widths) < _STRIDE_WINDOW:
            return 0.0
        mean = float(np.mean(widths))
        if mean <= 1e-6:
            return 0.0
        return float(np.std(widths) / mean)

    @staticmethod
    def _mobility_score(state: _TrackPostureState) -> float:
        """Strength of the mobility-device evidence in ``[0, 1]``.

        Combines a persistently square silhouette with slow, consistent
        motion. Both conditions are graded (not binary) so the intent stage
        receives a usable confidence rather than a cliff-edge flag.
        """
        if len(state.aspect_ratios) < _MOBILITY_MIN_SAMPLES:
            return 0.0

        mean_ratio = float(np.mean(state.aspect_ratios))
        mean_speed = float(np.mean(state.norm_speeds))
        speed_std = float(np.std(state.norm_speeds))

        # Squareness: 0 at an upright-pedestrian ratio (~0.55), 1 well past
        # the seated-silhouette threshold.
        squareness = _ramp(mean_ratio, 0.55, _MOBILITY_ASPECT_RATIO + 0.15)
        # Slowness: full credit when stationary/slow, none at a walking pace.
        slowness = 1.0 - _ramp(mean_speed, _MOBILITY_MAX_NORM_SPEED, 1.2)
        # Consistency: erratic speed (running, jostling) suppresses the score.
        consistency = 1.0 - _ramp(speed_std, 0.3, 0.8)

        return squareness * slowness * consistency

    def _expire_stale_states(self) -> None:
        stale = [
            track_id
            for track_id, state in self._states.items()
            if self._frame_count - state.last_seen_frame > _STATE_EXPIRY_FRAMES
        ]
        for track_id in stale:
            del self._states[track_id]
