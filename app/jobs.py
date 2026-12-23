"""In-memory transcription jobs and their progress fan-out.

A job outlives any single browser tab: the page may be reloaded, a second tab
may be opened, or nobody may be listening at all while the pipeline keeps
running. So the job itself holds the latest progress state, and every
/progress subscriber gets its own queue instead of all of them draining one
shared queue (where a second listener would steal events from the first and a
late one would wait forever on a job that had already finished).
"""
from __future__ import annotations

import asyncio
import threading
import time
from datetime import datetime, timezone
from typing import AsyncIterator

# Stages that end a job. Publishing one freezes the job: status, error and
# finished_at are set, every open stream receives it and closes, and anything
# published afterwards is ignored.
TERMINAL_STAGES = frozenset({"done", "error"})


class Job:
    """One transcription job: its state plus the listeners watching it."""

    def __init__(self, job_id: str, filename: str = "audio") -> None:
        self.id = job_id
        self.filename = filename
        self.created_at = datetime.now(timezone.utc).isoformat()
        self.status = "queued"            # queued | processing | done | error
        self.error: str | None = None
        self.result: list | None = None   # merged segments, once there are any
        self.finished_at: float | None = None   # time.monotonic(), for eviction
        # The last published event, verbatim. A new subscriber is handed this
        # first, so it starts from the present instead of from nothing.
        self._event: dict = {"stage": "queued", "pct": 0, "message": "Queued..."}
        self._pct: float = 0
        # publish() may run on a worker thread (decode progress) while the
        # event loop is subscribing, so state and the subscriber set share
        # one lock. It is only ever held for a few assignments and
        # non-blocking enqueues, never across an await.
        self._lock = threading.Lock()
        self._subscribers: set[tuple[asyncio.AbstractEventLoop, asyncio.Queue]] = set()

    @property
    def finished(self) -> bool:
        return self.finished_at is not None

    def publish(self, event: dict) -> None:
        """Record `event` as the job's current state and send it to every listener.

        Thread-safe: call it from the event loop or from a worker thread.
        Each listener's queue is fed through its own loop's
        call_soon_threadsafe, which is the only way to touch an asyncio.Queue
        from another thread and keeps events in publish order.
        """
        event = dict(event)
        with self._lock:
            if self.finished:
                return   # a late progress tick must not reopen a finished job
            self._event = event
            if event.get("pct") is not None:
                self._pct = event["pct"]
            stage = event.get("stage")
            if stage in TERMINAL_STAGES:
                self.status = stage
                if stage == "error":
                    self.error = event.get("message") or "Unknown error"
                self.finished_at = time.monotonic()
            elif self.status == "queued":
                self.status = "processing"
            # Delivery stays inside the lock so that every listener sees the
            # events in the one order the state went through, even with two
            # threads publishing at once. call_soon_threadsafe only enqueues
            # a callback; it never blocks or runs listener code here.
            for entry in list(self._subscribers):
                loop, queue = entry
                try:
                    loop.call_soon_threadsafe(queue.put_nowait, event)
                except RuntimeError:
                    # That listener's loop is gone; its stream died with it.
                    self._subscribers.discard(entry)
            if self.finished:
                self._subscribers.clear()

    async def subscribe(self) -> AsyncIterator[dict]:
        """Yield the current state at once, then every later event.

        Ends after the terminal event. Subscribing to a finished job yields
        just that terminal event. Reading the state and registering the queue
        happen under one lock, so no event can fall between the two.
        """
        entry = (asyncio.get_running_loop(), asyncio.Queue())
        with self._lock:
            event = dict(self._event)
            if not self.finished:
                self._subscribers.add(entry)
        try:
            while True:
                yield event
                if event.get("stage") in TERMINAL_STAGES:
                    return
                event = await entry[1].get()
        finally:
            with self._lock:
                self._subscribers.discard(entry)

    def snapshot(self) -> dict:
        """JSON-safe view of the job for GET /jobs."""
        with self._lock:
            event = self._event
            return {
                "id":         self.id,
                "filename":   self.filename,
                "status":     self.status,
                "stage":      event.get("stage"),
                "pct":        self._pct,
                "message":    event.get("message"),
                "error":      self.error,
                "created_at": self.created_at,
                # Where a failed job left its material (None otherwise).
                "audio_kept_at": event.get("audio_kept_at"),
                "rescue_file":   event.get("rescue_file"),
                # True when /result/{id}/{fmt} can serve a transcript even
                # though the job did not end cleanly.
                "has_result": self.result is not None,
            }
