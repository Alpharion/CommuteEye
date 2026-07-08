"""Data contracts and messaging for CommuteEye.

Defines the :class:`IntentEvent` payload — the single schema shared by the
vision pipeline, the telemetry layer, and the cabin UI — and a thread-safe
in-process :class:`EventBus` standing in for the LTE/5G machine-to-machine
broadcast link. Publishing is non-blocking: callbacks run on a small worker
pool so a slow subscriber (e.g. an SSE client draining slowly) can never
stall the OpenCV vision loop.
"""

from __future__ import annotations

import json
import logging
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict, dataclass, field
from typing import Callable, Dict, List

logger = logging.getLogger(__name__)

# The four discrete intent states the classifier can emit. Kept here (not in
# vision/) because every layer that consumes events needs the vocabulary.
INTENT_NORMAL = "normal"
INTENT_RUNNING = "running_to_catch"
INTENT_FLAGGING = "flagging_down"
INTENT_MOBILITY = "mobility_boarding"

VALID_INTENTS = frozenset(
    {INTENT_NORMAL, INTENT_RUNNING, INTENT_FLAGGING, INTENT_MOBILITY}
)

SCHEMA_VERSION = 1


@dataclass(frozen=True)
class IntentEvent:
    """A single classified passenger-intent observation.

    Attributes:
        track_id: Stable tracker identity of the person this event describes.
        intent_type: One of :data:`VALID_INTENTS`.
        confidence: How strongly the heuristics were met, in ``[0.0, 1.0]``.
        timestamp: Unix epoch seconds (``time.time()``) at classification.
            Wall-clock (not monotonic) deliberately: this value crosses the
            simulated network boundary and must be meaningful to receivers.
    """

    track_id: int
    intent_type: str
    confidence: float
    timestamp: float = field(default_factory=time.time)

    def __post_init__(self) -> None:
        if self.intent_type not in VALID_INTENTS:
            raise ValueError(
                f"Unknown intent_type {self.intent_type!r}; "
                f"expected one of {sorted(VALID_INTENTS)}"
            )
        if not 0.0 <= self.confidence <= 1.0:
            raise ValueError(
                f"confidence must be within [0.0, 1.0], got {self.confidence}"
            )

    def to_dict(self) -> Dict[str, object]:
        """Serialise to a plain dict (the wire schema)."""
        payload = asdict(self)
        payload["schema_version"] = SCHEMA_VERSION
        return payload

    def to_json(self) -> str:
        """Serialise to a compact JSON string."""
        return json.dumps(self.to_dict(), separators=(",", ":"))

    @property
    def is_alert(self) -> bool:
        """True for states the bus captain should be notified about."""
        return self.intent_type != INTENT_NORMAL


EventCallback = Callable[[IntentEvent], None]


class EventBus:
    """Thread-safe in-process publish/subscribe bus.

    Subscribers register a callback; ``publish`` dispatches each event to
    every subscriber on a background worker pool, so the caller returns
    immediately regardless of subscriber behaviour. Exceptions raised by a
    callback are logged and isolated — one faulty subscriber cannot affect
    the others or the publisher.
    """

    def __init__(self, *, max_workers: int = 4) -> None:
        self._lock = threading.Lock()
        self._subscribers: List[EventCallback] = []
        self._executor = ThreadPoolExecutor(
            max_workers=max_workers, thread_name_prefix="eventbus"
        )
        self._closed = False

    # ------------------------------------------------------------------ #
    # Subscription management
    # ------------------------------------------------------------------ #

    def subscribe(self, callback: EventCallback) -> None:
        """Register ``callback`` to receive every subsequently published event."""
        if not callable(callback):
            raise TypeError("subscriber callback must be callable")
        with self._lock:
            if self._closed:
                raise RuntimeError("cannot subscribe to a closed EventBus")
            if callback not in self._subscribers:
                self._subscribers.append(callback)
        logger.debug("Subscriber registered: %r", callback)

    def unsubscribe(self, callback: EventCallback) -> None:
        """Remove ``callback``; a no-op if it was never subscribed."""
        with self._lock:
            try:
                self._subscribers.remove(callback)
            except ValueError:
                pass

    @property
    def subscriber_count(self) -> int:
        with self._lock:
            return len(self._subscribers)

    # ------------------------------------------------------------------ #
    # Publishing
    # ------------------------------------------------------------------ #

    def publish(self, event: IntentEvent) -> None:
        """Dispatch ``event`` to all subscribers without blocking the caller."""
        if not isinstance(event, IntentEvent):
            raise TypeError(f"publish expects IntentEvent, got {type(event).__name__}")

        with self._lock:
            if self._closed:
                logger.warning("Dropping event published to closed EventBus: %s", event)
                return
            subscribers = list(self._subscribers)  # snapshot outside dispatch

        for callback in subscribers:
            self._executor.submit(self._dispatch, callback, event)

    @staticmethod
    def _dispatch(callback: EventCallback, event: IntentEvent) -> None:
        try:
            callback(event)
        except Exception:  # noqa: BLE001 — subscriber faults must be isolated
            logger.exception("Event subscriber %r raised while handling %s", callback, event)

    # ------------------------------------------------------------------ #
    # Lifecycle
    # ------------------------------------------------------------------ #

    def close(self, *, wait: bool = True) -> None:
        """Stop accepting events and shut the worker pool down."""
        with self._lock:
            if self._closed:
                return
            self._closed = True
            self._subscribers.clear()
        self._executor.shutdown(wait=wait)
        logger.info("EventBus closed")

    def __enter__(self) -> "EventBus":
        return self

    def __exit__(self, *exc_info: object) -> None:
        self.close()
