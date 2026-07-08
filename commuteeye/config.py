"""Command-line configuration for the CommuteEye prototype."""

from __future__ import annotations

import argparse
from dataclasses import dataclass


@dataclass(frozen=True)
class AppConfig:
    """Resolved runtime configuration."""

    source: str
    host: str
    port: int
    log_level: str


def parse_args(argv: list[str] | None = None) -> AppConfig:
    """Parse CLI arguments into an :class:`AppConfig`.

    Args:
        argv: Argument list override for testing; ``None`` uses ``sys.argv``.
    """
    parser = argparse.ArgumentParser(
        prog="commuteeye",
        description=(
            "CommuteEye software prototype — bus-stop passenger intent "
            "detection with a simulated in-cabin dashboard."
        ),
    )
    parser.add_argument(
        "--source",
        default="webcam",
        help=(
            'Video input: "webcam" (default) for the default camera, an '
            "integer camera index, or a path to a video file."
        ),
    )
    parser.add_argument(
        "--host",
        default="127.0.0.1",
        help="Bind address for the cabin dashboard server (default: %(default)s).",
    )
    parser.add_argument(
        "--port",
        type=int,
        default=5000,
        help="Port for the cabin dashboard server (default: %(default)s).",
    )
    parser.add_argument(
        "--log-level",
        default="INFO",
        choices=["DEBUG", "INFO", "WARNING", "ERROR"],
        help="Logging verbosity (default: %(default)s).",
    )

    args = parser.parse_args(argv)
    return AppConfig(
        source=args.source,
        host=args.host,
        port=args.port,
        log_level=args.log_level,
    )
