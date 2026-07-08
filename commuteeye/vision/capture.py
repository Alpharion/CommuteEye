"""Frame acquisition for the CommuteEye pipeline.

Provides a single :class:`VideoSource` abstraction over the two supported
inputs — a live webcam (the demo stand-in for the bus-stop HDR camera) and a
pre-recorded video file (for reproducible testing). Downstream stages consume
:class:`Frame` objects and never touch OpenCV capture handles directly, which
is what will let the capture layer be swapped for a GStreamer/RTSP source on
the Jetson without changes elsewhere.
"""

from __future__ import annotations

import logging
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Iterator, Optional, Union

import cv2
import numpy as np

logger = logging.getLogger(__name__)

# Sentinel accepted on the CLI (--source webcam) for the default camera.
WEBCAM_SOURCE = "webcam"

# Fallback FPS when the backend reports 0/NaN (common for webcams on Windows).
_DEFAULT_FPS = 30.0


class CaptureError(RuntimeError):
    """Raised when a video source cannot be opened or read from."""


@dataclass(frozen=True)
class Frame:
    """A single captured frame plus the metadata downstream stages need.

    Attributes:
        image: BGR image as produced by OpenCV.
        index: 0-based frame counter within this capture session.
        timestamp: Wall-clock capture time (``time.monotonic()`` domain) in
            seconds. Velocity computation uses deltas of this value, so it
            must be monotonic — never ``time.time()``.
    """

    image: np.ndarray = field(repr=False)
    index: int
    timestamp: float

    @property
    def width(self) -> int:
        return int(self.image.shape[1])

    @property
    def height(self) -> int:
        return int(self.image.shape[0])


class VideoSource:
    """Iterable video source wrapping ``cv2.VideoCapture``.

    Usage::

        with VideoSource.open("webcam") as source:
            for frame in source:
                process(frame)

    Iteration ends naturally when a file source is exhausted; a webcam source
    iterates until :meth:`close` is called or a read fails repeatedly.
    """

    # A webcam can transiently fail a read (e.g. driver hiccup); a file
    # returning no frame means EOF. Allow a few retries for live sources only.
    _MAX_CONSECUTIVE_READ_FAILURES = 5

    def __init__(self, capture: cv2.VideoCapture, *, is_live: bool, label: str) -> None:
        self._capture = capture
        self._is_live = is_live
        self._label = label
        self._frame_index = 0
        self._closed = False

        reported_fps = capture.get(cv2.CAP_PROP_FPS)
        self.nominal_fps: float = (
            float(reported_fps)
            if reported_fps and not np.isnan(reported_fps) and reported_fps > 0
            else _DEFAULT_FPS
        )
        self.frame_width = int(capture.get(cv2.CAP_PROP_FRAME_WIDTH))
        self.frame_height = int(capture.get(cv2.CAP_PROP_FRAME_HEIGHT))
        logger.info(
            "Opened %s (%dx%d @ %.1f fps nominal, live=%s)",
            label, self.frame_width, self.frame_height, self.nominal_fps, is_live,
        )

    # ------------------------------------------------------------------ #
    # Construction
    # ------------------------------------------------------------------ #

    @classmethod
    def open(cls, source: Union[str, int, Path]) -> "VideoSource":
        """Open a video source.

        Args:
            source: ``"webcam"`` (or an integer camera index) for a live
                camera, otherwise a path to a video file.

        Raises:
            CaptureError: if the source cannot be opened.
        """
        if isinstance(source, int):
            return cls._open_camera(source)
        if isinstance(source, str) and source.strip().lower() == WEBCAM_SOURCE:
            return cls._open_camera(0)
        if isinstance(source, str) and source.strip().isdigit():
            return cls._open_camera(int(source.strip()))

        path = Path(source)
        if not path.is_file():
            raise CaptureError(f"Video file not found: {path}")
        capture = cv2.VideoCapture(str(path))
        if not capture.isOpened():
            capture.release()
            raise CaptureError(f"OpenCV could not open video file: {path}")
        return cls(capture, is_live=False, label=f"file:{path.name}")

    @classmethod
    def _open_camera(cls, index: int) -> "VideoSource":
        # CAP_DSHOW avoids the multi-second MSMF startup delay on Windows;
        # harmless flag elsewhere (OpenCV falls back to the default backend).
        capture = cv2.VideoCapture(index, cv2.CAP_DSHOW)
        if not capture.isOpened():
            capture.release()
            capture = cv2.VideoCapture(index)
        if not capture.isOpened():
            capture.release()
            raise CaptureError(
                f"Could not open camera index {index}. "
                "Check that a webcam is connected and not in use by another app."
            )
        return cls(capture, is_live=True, label=f"camera:{index}")

    # ------------------------------------------------------------------ #
    # Iteration
    # ------------------------------------------------------------------ #

    def __iter__(self) -> Iterator[Frame]:
        return self

    def __next__(self) -> Frame:
        frame = self.read()
        if frame is None:
            raise StopIteration
        return frame

    def read(self) -> Optional[Frame]:
        """Read the next frame, or ``None`` on end-of-stream.

        Raises:
            CaptureError: if a live source fails repeatedly, indicating the
                camera was disconnected rather than a transient glitch.
        """
        if self._closed:
            return None

        failures = 0
        while True:
            ok, image = self._capture.read()
            if ok and image is not None:
                frame = Frame(
                    image=image,
                    index=self._frame_index,
                    timestamp=time.monotonic(),
                )
                self._frame_index += 1
                return frame

            if not self._is_live:
                logger.info("End of video file after %d frames", self._frame_index)
                return None

            failures += 1
            if failures >= self._MAX_CONSECUTIVE_READ_FAILURES:
                raise CaptureError(
                    "Camera stopped delivering frames "
                    f"({failures} consecutive read failures)."
                )
            logger.warning("Transient camera read failure (%d), retrying", failures)
            time.sleep(0.05)

    # ------------------------------------------------------------------ #
    # Lifecycle
    # ------------------------------------------------------------------ #

    @property
    def is_live(self) -> bool:
        return self._is_live

    def close(self) -> None:
        if not self._closed:
            self._closed = True
            self._capture.release()
            logger.info("Closed %s", self._label)

    def __enter__(self) -> "VideoSource":
        return self

    def __exit__(self, *exc_info: object) -> None:
        self.close()
