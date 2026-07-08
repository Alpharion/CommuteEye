"""In-cabin dashboard server: Flask + Server-Sent Events.

Simulates the ESP32 + 7-inch TFT operator console. The vision process
publishes :class:`IntentEvent` objects onto the shared :class:`EventBus`;
each connected browser holds an open ``/stream`` SSE response fed by its own
bounded queue. The bus→queue handoff is the thread boundary: bus worker
threads only ever do a non-blocking ``put`` here, so a slow or stalled
browser can never back-pressure the OpenCV vision loop — if a client queue
fills, events are dropped for that client (with a log line) and everyone
else is unaffected.
"""

from __future__ import annotations

import logging
import queue
from typing import Iterator

from flask import Flask, Response, send_from_directory

from commuteeye.telemetry.events import EventBus, IntentEvent

logger = logging.getLogger(__name__)

# Per-client buffer. 256 events is ~minutes of alert traffic; a client this
# far behind is effectively dead and will be reaped by its next failed write.
_CLIENT_QUEUE_SIZE = 256

# Seconds between SSE comment heartbeats when no events flow. Keeps proxies
# from idling the connection out and lets us notice disconnected clients.
_HEARTBEAT_SECONDS = 15.0


def create_app(bus: EventBus) -> Flask:
    """Build the dashboard Flask app wired to the shared event bus."""
    app = Flask(__name__, static_folder="static")

    @app.route("/")
    def index() -> Response:
        return send_from_directory(app.static_folder, "index.html")

    @app.route("/healthz")
    def healthz() -> dict:
        return {"status": "ok", "subscribers": bus.subscriber_count}

    @app.route("/stream")
    def stream() -> Response:
        client_queue: "queue.Queue[str]" = queue.Queue(maxsize=_CLIENT_QUEUE_SIZE)

        def on_event(event: IntentEvent) -> None:
            # Runs on EventBus worker threads — must never block.
            try:
                client_queue.put_nowait(event.to_json())
            except queue.Full:
                logger.warning("SSE client queue full; dropping event %s", event)

        def generate() -> Iterator[str]:
            bus.subscribe(on_event)
            logger.info("SSE client connected (subscribers=%d)", bus.subscriber_count)
            try:
                # Ask the browser to wait 2 s before auto-reconnecting.
                yield "retry: 2000\n\n"
                while True:
                    try:
                        payload = client_queue.get(timeout=_HEARTBEAT_SECONDS)
                        yield f"data: {payload}\n\n"
                    except queue.Empty:
                        # SSE comment line — ignored by EventSource, but the
                        # write raises once the socket is gone, unwinding the
                        # generator so `finally` unsubscribes this client.
                        yield ": heartbeat\n\n"
            finally:
                bus.unsubscribe(on_event)
                logger.info(
                    "SSE client disconnected (subscribers=%d)", bus.subscriber_count
                )

        return Response(
            generate(),
            mimetype="text/event-stream",
            headers={
                "Cache-Control": "no-cache",
                "X-Accel-Buffering": "no",  # disable proxy buffering (nginx et al.)
                "Connection": "keep-alive",
            },
        )

    return app


def run_server(bus: EventBus, *, host: str = "127.0.0.1", port: int = 5000) -> None:
    """Run the dashboard server (blocking — call from a background thread).

    ``threaded=True`` gives every SSE client its own handler thread;
    ``use_reloader=False`` is required because the reloader forks a child
    process, which would double-run the vision pipeline.
    """
    app = create_app(bus)
    logger.info("Cabin dashboard on http://%s:%d", host, port)
    app.run(host=host, port=port, threaded=True, use_reloader=False, debug=False)
