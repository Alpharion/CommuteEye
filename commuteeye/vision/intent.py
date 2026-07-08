"""Stage 3 of the CommuteEye pipeline: rule-based intent classification.

Fuses Stage-1 motion state (velocity, speed) with Stage-2 posture features
into one of four discrete passenger intents:

* ``running_to_catch`` — high normalised speed plus forward torso lean.
* ``flagging_down``    — wrist held above the shoulder line across a rolling
                         3-frame buffer, regardless of velocity.
* ``mobility_boarding`` — mobility-device silhouette profile at a slow
                          approach / stationary waiting pace.
* ``normal``           — baseline.

Each intent is scored on graded 0→1 ramps rather than hard cliffs, so the
emitted confidence reflects how strongly the heuristics were met. A small
per-track state machine debounces transitions: a new intent must win for two
consecutive frames before it is adopted, and an alert only clears after the
evidence has been absent for several frames. Events are emitted on state
change (plus a periodic keep-alive for ongoing alerts) — not every frame —
so the telemetry link carries decisions, not noise.

Speeds are normalised by bbox height (body-heights per second), making the
thresholds invariant to both camera resolution and subject distance.
"""

from __future__ import annotations

import logging
from collections import deque
from dataclasses import dataclass, field
from typing import Deque, Dict, List, Optional, Tuple

from commuteeye.telemetry.events import (
    INTENT_FLAGGING,
    INTENT_MOBILITY,
    INTENT_NORMAL,
    INTENT_RUNNING,
    IntentEvent,
)
from commuteeye.vision.detector import TrackedPerson
from commuteeye.vision.posture import PostureFeatures

logger = logging.getLogger(__name__)

# Tracks younger than this have unreliable velocity/rolling features.
_MIN_TRACK_AGE_FRAMES = 5

# Flagging: wrist must be raised in every one of the last N frames.
_FLAG_BUFFER_SIZE = 3

# Running thresholds (speed in body-heights/second, lean in degrees).
_RUN_SPEED_MIN = 0.9
_RUN_SPEED_MAX = 2.2
_RUN_LEAN_MIN = 12.0
_RUN_LEAN_MAX = 30.0
_RUN_STRIDE_MIN = 0.03
_RUN_STRIDE_MAX = 0.12

# Mobility: slow approach or stationary waiting.
_MOBILITY_MAX_NORM_SPEED = 0.6

# A candidate intent must score at least this to displace `normal`.
_MIN_CONFIDENCE = 0.40

# Debounce: frames a new intent must persist before adoption, and frames of
# absent evidence before an active alert reverts to normal.
_ADOPT_FRAMES = 2
_RELEASE_FRAMES = 10

# Ongoing alerts are re-broadcast at this interval so late subscribers (or a
# reconnecting cabin unit) still learn about them.
_KEEPALIVE_SECONDS = 3.0

# Higher wins when scores tie; an accessibility boarding need outranks a wave,
# which outranks someone already running (they are alerting us themselves).
_PRIORITY = {INTENT_MOBILITY: 3, INTENT_FLAGGING: 2, INTENT_RUNNING: 1}


def _ramp(value: float, low: float, high: float) -> float:
    """Linear 0→1 ramp of ``value`` across ``[low, high]``, clamped."""
    if high <= low:
        return 1.0 if value >= high else 0.0
    return float(min(1.0, max(0.0, (value - low) / (high - low))))


@dataclass
class _TrackIntentState:
    """Per-identity debounce and emission state."""

    arm_raised_buffer: Deque[bool] = field(
        default_factory=lambda: deque(maxlen=_FLAG_BUFFER_SIZE)
    )
    arm_margin_buffer: Deque[float] = field(
        default_factory=lambda: deque(maxlen=_FLAG_BUFFER_SIZE)
    )
    current_intent: str = INTENT_NORMAL
    candidate_intent: str = INTENT_NORMAL
    candidate_streak: int = 0
    release_streak: int = 0
    last_emit_time: float = 0.0
    last_seen_frame: int = 0


class IntentClassifier:
    """Fuses motion and posture features into debounced intent events.

    Call :meth:`classify` once per frame with the outputs of the detector and
    posture stages. Returns only the events worth transmitting (state changes
    and keep-alives); an empty list means nothing changed.
    """

    def __init__(self) -> None:
        self._states: Dict[int, _TrackIntentState] = {}
        self._frame_count = 0

    # ------------------------------------------------------------------ #
    # Public API
    # ------------------------------------------------------------------ #

    def classify(
        self,
        people: List[TrackedPerson],
        features_by_id: Dict[int, PostureFeatures],
        timestamp: float,
    ) -> List[IntentEvent]:
        """Classify every tracked person and return the events to publish.

        Args:
            people: Current tracks from :class:`PersonDetector`.
            features_by_id: Matching features from :class:`PostureAnalyzer`.
            timestamp: Wall-clock time (``time.time()``) for event stamping
                and keep-alive pacing.
        """
        self._frame_count += 1
        events: List[IntentEvent] = []

        for person in people:
            features = features_by_id.get(person.track_id)
            if features is None:
                continue

            state = self._states.setdefault(person.track_id, _TrackIntentState())
            state.last_seen_frame = self._frame_count
            state.arm_raised_buffer.append(features.arm_raised)
            state.arm_margin_buffer.append(features.arm_raise_margin)

            if person.age_frames < _MIN_TRACK_AGE_FRAMES:
                continue

            intent, confidence = self._score(person, features, state)
            event = self._transition(state, person.track_id, intent, confidence, timestamp)
            if event is not None:
                events.append(event)

        self._expire_stale_states()
        return events

    def current_intent(self, track_id: int) -> str:
        """The debounced intent currently held for ``track_id``."""
        state = self._states.get(track_id)
        return state.current_intent if state is not None else INTENT_NORMAL

    def reset(self) -> None:
        self._states.clear()
        self._frame_count = 0

    # ------------------------------------------------------------------ #
    # Scoring
    # ------------------------------------------------------------------ #

    def _score(
        self,
        person: TrackedPerson,
        features: PostureFeatures,
        state: _TrackIntentState,
    ) -> Tuple[str, float]:
        """Score all intents and return the winning ``(intent, confidence)``."""
        norm_speed = (
            person.speed / person.bbox_height if person.bbox_height > 1e-3 else 0.0
        )

        scores: Dict[str, float] = {
            INTENT_RUNNING: self._score_running(norm_speed, features),
            INTENT_FLAGGING: self._score_flagging(state),
            INTENT_MOBILITY: self._score_mobility(norm_speed, features),
        }

        best_intent, best_score = max(
            scores.items(), key=lambda item: (item[1], _PRIORITY[item[0]])
        )
        if best_score < _MIN_CONFIDENCE:
            return (INTENT_NORMAL, 1.0 - best_score)
        return (best_intent, best_score)

    @staticmethod
    def _score_running(norm_speed: float, features: PostureFeatures) -> float:
        """High velocity magnitude plus significant forward torso lean.

        Lean is required (a fast cyclist passing behind the shelter stays
        upright); stride activity is a supporting signal that sharpens the
        confidence but cannot trigger on its own.
        """
        speed_score = _ramp(norm_speed, _RUN_SPEED_MIN, _RUN_SPEED_MAX)
        if speed_score <= 0.0:
            return 0.0

        if features.torso_lean_degrees is None:
            # Torso not observable — do not fabricate a lean signal.
            return 0.0
        lean_score = _ramp(features.torso_lean_degrees, _RUN_LEAN_MIN, _RUN_LEAN_MAX)
        if lean_score <= 0.0:
            return 0.0

        stride_score = _ramp(features.stride_activity, _RUN_STRIDE_MIN, _RUN_STRIDE_MAX)
        return 0.50 * speed_score + 0.35 * lean_score + 0.15 * stride_score

    @staticmethod
    def _score_flagging(state: _TrackIntentState) -> float:
        """Wrist above the shoulder line across the whole rolling buffer."""
        buffer = state.arm_raised_buffer
        if len(buffer) < _FLAG_BUFFER_SIZE or not all(buffer):
            return 0.0
        # Sustained raise confirmed — grade by how emphatic the gesture is.
        mean_margin = sum(state.arm_margin_buffer) / len(state.arm_margin_buffer)
        return max(0.45, _ramp(mean_margin, 0.20, 0.60))

    @staticmethod
    def _score_mobility(norm_speed: float, features: PostureFeatures) -> float:
        """Mobility-device silhouette at a slow / stationary pace."""
        if not features.mobility_profile:
            return 0.0
        if norm_speed > _MOBILITY_MAX_NORM_SPEED:
            return 0.0
        return features.mobility_score

    # ------------------------------------------------------------------ #
    # Debounced state machine + emission policy
    # ------------------------------------------------------------------ #

    def _transition(
        self,
        state: _TrackIntentState,
        track_id: int,
        proposed: str,
        confidence: float,
        timestamp: float,
    ) -> Optional[IntentEvent]:
        """Apply debouncing and decide whether an event should be emitted."""
        if proposed == state.candidate_intent:
            state.candidate_streak += 1
        else:
            state.candidate_intent = proposed
            state.candidate_streak = 1

        adopted = False
        if proposed != state.current_intent:
            if proposed == INTENT_NORMAL:
                # Alerts release slowly so one dropped skeleton frame does not
                # flap the cabin display.
                state.release_streak += 1
                if state.release_streak >= _RELEASE_FRAMES:
                    adopted = True
            elif state.candidate_streak >= _ADOPT_FRAMES:
                adopted = True
        else:
            state.release_streak = 0

        if adopted:
            logger.info(
                "Track %d intent: %s -> %s (confidence %.2f)",
                track_id, state.current_intent, proposed, confidence,
            )
            state.current_intent = proposed
            state.release_streak = 0
            state.last_emit_time = timestamp
            return IntentEvent(
                track_id=track_id,
                intent_type=proposed,
                confidence=round(confidence, 3),
                timestamp=timestamp,
            )

        # Keep-alive re-broadcast for ongoing alerts.
        if (
            state.current_intent != INTENT_NORMAL
            and proposed == state.current_intent
            and timestamp - state.last_emit_time >= _KEEPALIVE_SECONDS
        ):
            state.last_emit_time = timestamp
            return IntentEvent(
                track_id=track_id,
                intent_type=state.current_intent,
                confidence=round(confidence, 3),
                timestamp=timestamp,
            )

        return None

    def _expire_stale_states(self) -> None:
        stale = [
            track_id
            for track_id, state in self._states.items()
            if self._frame_count - state.last_seen_frame > _RELEASE_FRAMES * 6
        ]
        for track_id in stale:
            del self._states[track_id]
