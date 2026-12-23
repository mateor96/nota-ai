"""Tests for app.jobs.Job — job state plus the fan-out to /progress listeners.

The contract: the job always knows its latest state; every listener gets that
state on connecting and then each later event up to the terminal one; and
publish() may be called from a worker thread.
"""
from __future__ import annotations

import asyncio
import threading

from app.jobs import Job


async def _listen(job: Job, into: list) -> None:
    async for event in job.subscribe():
        into.append(event)


async def _start_listener(job: Job) -> tuple[asyncio.Task, list]:
    events: list = []
    task = asyncio.create_task(_listen(job, events))
    await asyncio.sleep(0)   # run up to the first await: registered
    return task, events


# ── State kept on the job ────────────────────────────────────────────────────

def test_new_job_is_queued():
    job = Job("j", "talk.mp3")
    snap = job.snapshot()
    assert (snap["id"], snap["filename"], snap["status"], snap["stage"]) == ("j", "talk.mp3", "queued", "queued")
    assert snap["pct"] == 0 and snap["error"] is None and snap["has_result"] is False
    assert not job.finished


def test_publish_updates_state():
    job = Job("j")
    job.publish({"stage": "processing", "pct": 10, "message": "Transcribing..."})
    snap = job.snapshot()
    assert (snap["status"], snap["stage"], snap["pct"], snap["message"]) == (
        "processing", "processing", 10, "Transcribing...")
    assert not job.finished


def test_done_event_finishes_job():
    job = Job("j")
    job.publish({"stage": "done", "pct": 100, "message": "Done!"})
    assert job.status == "done" and job.finished and job.error is None
    assert job.finished_at is not None


def test_error_event_keeps_last_pct_and_records_error():
    job = Job("j")
    job.publish({"stage": "processing", "pct": 80, "message": "Identifying speakers..."})
    job.publish({"stage": "error", "message": "MLX exploded", "audio_kept_at": "/kept/a.mp3"})
    snap = job.snapshot()
    assert (snap["status"], snap["stage"], snap["error"]) == ("error", "error", "MLX exploded")
    assert snap["pct"] == 80   # the error event has no pct; the bar stays where it was
    assert snap["audio_kept_at"] == "/kept/a.mp3"


def test_events_after_the_terminal_one_are_ignored():
    """A progress tick still in flight from a worker thread must not reopen the job."""
    job = Job("j")
    job.publish({"stage": "done", "pct": 100, "message": "Done!"})
    finished_at = job.finished_at
    job.publish({"stage": "processing", "pct": 55, "message": "Transcribing..."})
    job.publish({"stage": "error", "message": "late"})
    assert job.status == "done" and job.error is None
    assert job.snapshot()["pct"] == 100
    assert job.finished_at == finished_at


def test_publish_copies_the_event():
    job = Job("j")
    event = {"stage": "processing", "pct": 10}
    job.publish(event)
    event["pct"] = 99
    assert job.snapshot()["pct"] == 10


# ── Fan-out ──────────────────────────────────────────────────────────────────

async def test_all_listeners_receive_every_event():
    job = Job("j")
    job.publish({"stage": "normalizing", "pct": 5})
    (t1, e1), (t2, e2), (t3, e3) = [await _start_listener(job) for _ in range(3)]

    job.publish({"stage": "processing", "pct": 10})
    job.publish({"stage": "done", "pct": 100})
    await asyncio.wait_for(asyncio.gather(t1, t2, t3), timeout=5)

    expected = [{"stage": "normalizing", "pct": 5}, {"stage": "processing", "pct": 10}, {"stage": "done", "pct": 100}]
    assert e1 == expected and e2 == expected and e3 == expected


async def test_listener_joining_midway_starts_from_current_state():
    job = Job("j")
    job.publish({"stage": "normalizing", "pct": 5})
    t1, e1 = await _start_listener(job)
    job.publish({"stage": "processing", "pct": 10})
    await asyncio.sleep(0)
    t2, e2 = await _start_listener(job)
    job.publish({"stage": "done", "pct": 100})
    await asyncio.wait_for(asyncio.gather(t1, t2), timeout=5)

    assert [e["pct"] for e in e1] == [5, 10, 100]
    assert [e["pct"] for e in e2] == [10, 100]   # no replay of history, no gap


async def test_subscribing_to_finished_job_yields_terminal_event_and_ends():
    job = Job("j")
    job.publish({"stage": "error", "message": "boom"})
    events: list = []
    await asyncio.wait_for(_listen(job, events), timeout=5)
    assert events == [{"stage": "error", "message": "boom"}]
    assert job._subscribers == set()


async def test_listener_that_goes_away_is_unregistered():
    job = Job("j")
    task, _ = await _start_listener(job)
    assert len(job._subscribers) == 1
    task.cancel()
    await asyncio.gather(task, return_exceptions=True)
    assert job._subscribers == set()
    job.publish({"stage": "done", "pct": 100})   # nobody listening: must not raise


async def test_finishing_drops_all_listeners():
    job = Job("j")
    task, events = await _start_listener(job)
    job.publish({"stage": "done", "pct": 100})
    assert job._subscribers == set()
    await asyncio.wait_for(task, timeout=5)
    assert events[-1]["stage"] == "done"


# ── Thread safety ────────────────────────────────────────────────────────────

async def test_publish_from_worker_threads_reaches_listeners_in_order():
    """Progress reported from executor threads: nothing lost, order kept per thread."""
    job = Job("j")
    (t1, e1), (t2, e2) = [await _start_listener(job) for _ in range(2)]
    per_thread = 200

    def worker(name: str) -> None:
        for i in range(per_thread):
            job.publish({"stage": "processing", "pct": i, "src": name})

    threads = [threading.Thread(target=worker, args=(n,)) for n in ("a", "b")]
    for t in threads:
        t.start()
    await asyncio.get_running_loop().run_in_executor(None, lambda: [t.join() for t in threads])
    job.publish({"stage": "done", "pct": 100})
    await asyncio.wait_for(asyncio.gather(t1, t2), timeout=5)

    for events in (e1, e2):
        assert events[0]["stage"] == "queued" and events[-1]["stage"] == "done"
        body = events[1:-1]
        assert len(body) == 2 * per_thread
        for name in ("a", "b"):
            assert [e["pct"] for e in body if e["src"] == name] == list(range(per_thread))
    assert e1 == e2   # both listeners saw one and the same sequence


def test_listener_whose_loop_is_gone_is_dropped():
    """A stream's event loop may be closed while the job runs on; publishing
    must shrug that off rather than fail the pipeline."""
    job = Job("j")
    loop = asyncio.new_event_loop()
    agen = job.subscribe()
    loop.run_until_complete(agen.__anext__())   # registered on `loop`
    loop.close()
    assert len(job._subscribers) == 1

    job.publish({"stage": "processing", "pct": 10})

    assert job._subscribers == set()
    assert job.snapshot()["pct"] == 10
