import asyncio
import json
from datetime import timezone
from threading import Thread

import pytest
from fastapi.testclient import TestClient

from sleepwalker.server.api.jobs import stream_job_events
from sleepwalker.server.app import create_app
from sleepwalker.server.core.jobs import ActiveJobExistsError, JobError, JobExecutionError, JobExecutor, JobPhase, JobService, JobState
from sleepwalker.server.core.storage import TemporaryStorage


def finished(service, state):
    job = service.create("sess-test", "inference")
    if state == JobState.CANCELLED:
        service.request_cancel(job.id)
        service.mark_cancelled(job.id)
    else:
        service.mark_running(job.id, JobPhase.INFERENCE, "Running inference")
        if state == JobState.SUCCEEDED:
            service.mark_succeeded(job.id)
        else:
            service.mark_failed(job.id, JobError("INFERENCE_FAILED", "failed"))
    return job


def events(text):
    result = []
    for block in text.split("\n\n"):
        fields = dict(line.split(": ", 1) for line in block.splitlines() if ": " in line)
        if "event" in fields:
            result.append((fields["event"], json.loads(fields["data"])))
    return result


# Job service and executor

def test_job_moves_through_its_states() -> None:
    service = JobService()
    job = service.create("sess-test", "inference")
    assert job.id.startswith("job_") and service.get(job.id) is job and service.get("unknown") is None
    assert (job.state, job.phase, job.progress, job.message, job.error) == (JobState.QUEUED, None, None, "Waiting for execution", None)
    assert job.created_at.tzinfo is timezone.utc and job.updated_at == job.created_at
    assert service.has_active_job("sess-test") and not service.has_active_job("unknown")

    assert service.mark_running(job.id, phase=JobPhase.LOADING, message="Loading model") is job
    assert (job.state, job.phase, job.progress) == (JobState.RUNNING, JobPhase.LOADING, None)
    with pytest.raises(ValueError, match="cannot transition from running to running"):
        service.mark_running(job.id, phase=JobPhase.LOADING, message="Loading model")

    service.update_progress(job.id, phase=JobPhase.INFERENCE, progress=0.42, message="Running inference")
    assert (job.phase, job.progress, job.message) == (JobPhase.INFERENCE, 0.42, "Running inference")
    for invalid in (-0.1, 1.1, float("nan")):
        with pytest.raises(ValueError, match="between 0.0 and 1.0"):
            service.update_progress(job.id, phase=JobPhase.INFERENCE, progress=invalid, message="Running inference")

    service.mark_succeeded(job.id)
    assert (job.state, job.phase, job.progress, job.message, job.error) == (JobState.SUCCEEDED, None, 1.0, "Inference completed", None)
    assert not service.has_active_job("sess-test")
    with pytest.raises(ValueError, match="cannot transition from succeeded to succeeded"):
        service.mark_succeeded(job.id)


def test_failed_job_keeps_its_last_progress() -> None:
    service = JobService()
    job = service.create("sess-test", "inference")
    service.mark_running(job.id, phase=JobPhase.INFERENCE, message="Running inference")
    service.update_progress(job.id, phase=JobPhase.INFERENCE, progress=0.25, message="Running inference")
    error = JobError(code="INFERENCE_FAILED", message="Model execution failed.", details={"model_id": "model-a"})
    service.mark_failed(job.id, error)
    assert (job.state, job.phase, job.progress, job.message, job.error) == (JobState.FAILED, JobPhase.INFERENCE, 0.25, "Model execution failed.", error)


@pytest.mark.parametrize("start_running", [False, True])
def test_session_has_one_active_job_until_it_is_cancelled(start_running: bool) -> None:
    service = JobService()
    job = service.create_if_session_idle(session_id="sess-test", job_type="inference")
    with pytest.raises(ActiveJobExistsError) as exc_info:
        service.create_if_session_idle(session_id="sess-test", job_type="inference")
    assert exc_info.value.job is job
    if start_running:
        service.mark_running(job.id, JobPhase.INFERENCE, "Running inference")

    assert service.request_cancel(job.id) is job
    assert job.state == JobState.CANCELLING and service.has_active_job("sess-test")
    service.mark_cancelled(job.id)
    assert (job.state, job.phase, job.progress) == (JobState.CANCELLED, None, None)
    with pytest.raises(ValueError, match="cannot transition from cancelled to cancelling"):
        service.request_cancel(job.id)

    replacement = service.create_if_session_idle(session_id="sess-test", job_type="inference")
    assert replacement.id != job.id and replacement.state == JobState.QUEUED


def test_executor_completes_successful_job() -> None:
    service = JobService()
    job = service.create("sess-test", "inference")
    calls = []

    def operation(report_progress, check_cancelled) -> None:
        calls.append(True)
        check_cancelled()
        report_progress(JobPhase.PREPROCESSING, None, "Preparing EDF data")
        report_progress(JobPhase.INFERENCE, 0.5, "Running inference")

    assert JobExecutor(service).execute(job.id, operation) is job
    assert calls and (job.state, job.phase, job.progress, job.message, job.error) == (JobState.SUCCEEDED, None, 1.0, "Inference completed", None)


@pytest.mark.parametrize(("error", "code", "message"), [
    (JobExecutionError(code="MODEL_INCOMPATIBLE", message="Model is incompatible with the recording.", details={"model_id": "model-a"}), "MODEL_INCOMPATIBLE", "Model is incompatible with the recording."),
    (RuntimeError("secret implementation detail"), "INTERNAL_ERROR", None),
    (MemoryError("allocator detail"), "RESOURCE_EXHAUSTED", "Inference could not be completed because compute memory was exhausted."),
], ids=["safe", "unexpected", "memory"])
def test_executor_reports_errors_without_internal_details(error, code, message) -> None:
    service = JobService()
    job = service.create("sess-test", "inference")

    def operation(_report_progress, _check_cancelled) -> None:
        raise error

    JobExecutor(service).execute(job.id, operation)
    assert job.state == JobState.FAILED and job.error.code == code
    if message:
        assert job.error.message == message
    if isinstance(error, JobExecutionError):
        assert job.error.details == {"model_id": "model-a"}
    else:
        assert str(error) not in job.error.message


def test_executor_acknowledges_cancellation_without_storing_success() -> None:
    service = JobService()
    job = service.create("sess-test", "inference")

    def operation(_report_progress, check_cancelled) -> None:
        service.request_cancel(job.id)
        check_cancelled()

    assert JobExecutor(service).execute(job.id, operation) is job
    assert (job.state, job.progress, job.message) == (JobState.CANCELLED, None, "Cancelled")


def test_executor_does_not_start_job_with_pending_cancellation() -> None:
    service = JobService()
    job = service.create("sess-test", "inference")
    service.request_cancel(job.id)
    calls = []
    JobExecutor(service).execute(job.id, lambda *_: calls.append(True))
    assert not calls and job.state == JobState.CANCELLED


# Subscriptions behind the SSE stream

def test_subscription_delivers_initial_then_latest_state_as_snapshots() -> None:
    async def scenario():
        service = JobService()
        job = service.create("sess-test", "inference")
        subscription = service.subscribe(job.id)
        assert (await subscription.get()).state == JobState.QUEUED

        service.mark_running(job.id, JobPhase.LOADING, "Loading model")
        service.update_progress(job.id, phase=JobPhase.INFERENCE, progress=0.42, message="Running")
        snapshot = await subscription.get()
        assert (snapshot.state, snapshot.progress) == (JobState.RUNNING, 0.42)
        assert snapshot is not job
        service.unsubscribe(job.id, subscription)

    asyncio.run(scenario())


def test_worker_thread_wakes_waiting_subscription() -> None:
    async def scenario():
        service = JobService()
        job = service.create("sess-test", "export")
        subscription = service.subscribe(job.id)
        await subscription.get()
        waiting = asyncio.create_task(subscription.get())
        await asyncio.sleep(0)
        worker = Thread(target=service.mark_running, args=(job.id, JobPhase.EXPORTING, "Exporting"))
        worker.start()
        try:
            update = await asyncio.wait_for(waiting, timeout=1.0)
            assert (update.state, update.phase) == (JobState.RUNNING, JobPhase.EXPORTING)
        finally:
            worker.join(timeout=1.0)
            service.unsubscribe(job.id, subscription)

    asyncio.run(scenario())


def test_multiple_clients_and_jobs_have_independent_subscriptions() -> None:
    async def scenario():
        service = JobService()
        job = service.create("sess-a", "inference")
        other_job = service.create("sess-b", "import")
        first, second, other = service.subscribe(job.id), service.subscribe(job.id), service.subscribe(other_job.id)
        for subscription in (first, second, other):
            await subscription.get()

        service.mark_running(job.id, JobPhase.INFERENCE, "Running")
        first_update, second_update = await first.get(), await second.get()
        assert first_update.state == second_update.state == JobState.RUNNING
        assert first_update is not second_update
        with pytest.raises(asyncio.TimeoutError):
            await asyncio.wait_for(other.get(), timeout=0.01)

        service.unsubscribe(job.id, first)
        service.request_cancel(job.id)
        assert (await second.get()).state == JobState.CANCELLING
        service.unsubscribe(job.id, second)
        service.unsubscribe(other_job.id, other)
        assert service._subscriptions == {}

    asyncio.run(scenario())


def test_slow_client_gets_only_the_terminal_state() -> None:
    async def scenario():
        service = JobService()
        job = service.create("sess-test", "inference")
        subscription = service.subscribe(job.id)
        service.mark_running(job.id, JobPhase.INFERENCE, "Running")
        for step in range(1000):
            service.update_progress(job.id, phase=JobPhase.INFERENCE, progress=step / 1000, message="Running")
        service.mark_succeeded(job.id)

        update = await asyncio.wait_for(subscription.get(), timeout=1.0)
        assert (update.state, update.progress) == (JobState.SUCCEEDED, 1.0)
        with pytest.raises(asyncio.TimeoutError):
            await asyncio.wait_for(subscription.get(), timeout=0.01)
        service.unsubscribe(job.id, subscription)

    asyncio.run(scenario())


def test_cancellation_is_published_once_and_failure_details_are_copied() -> None:
    async def scenario():
        service = JobService()
        cancelled = service.create("sess-a", "inference")
        subscription = service.subscribe(cancelled.id)
        await subscription.get()
        service.request_cancel(cancelled.id)
        service.request_cancel(cancelled.id)
        assert (await subscription.get()).state == JobState.CANCELLING
        service.mark_cancelled(cancelled.id)
        assert (await subscription.get()).state == JobState.CANCELLED
        with pytest.raises(asyncio.TimeoutError):
            await asyncio.wait_for(subscription.get(), timeout=0.01)
        service.unsubscribe(cancelled.id, subscription)

        failed = service.create("sess-b", "import")
        subscription = service.subscribe(failed.id)
        service.mark_running(failed.id, JobPhase.IMPORTING, "Importing")
        error = JobError("INVALID_BUNDLE", "Invalid workspace", {"filename": "original.zip"})
        service.mark_failed(failed.id, error)
        error.details["filename"] = "changed.zip"
        assert (await subscription.get()).error.details == {"filename": "original.zip"}
        service.unsubscribe(failed.id, subscription)

    asyncio.run(scenario())


def test_deleted_job_wakes_subscribers_and_removes_registrations() -> None:
    async def scenario():
        service = JobService()
        job = service.create("sess-test", "inference")
        subscription = service.subscribe(job.id)
        await subscription.get()
        assert service.delete_session("sess-test") == 1
        assert await asyncio.wait_for(subscription.get(), timeout=1.0) is None
        assert service._subscriptions == {}
        with pytest.raises(KeyError):
            service.subscribe(job.id)
        service.unsubscribe(job.id, subscription)

    asyncio.run(scenario())


def test_stream_heartbeats_and_client_close_release_subscription() -> None:
    async def scenario():
        service = JobService()
        job = service.create("sess-test", "export")
        stream = stream_job_events(job.id, service, service.subscribe(job.id), heartbeat_seconds=0.005)
        try:
            assert (await stream.__anext__()).startswith("event: job_update\n")
            assert await stream.__anext__() == ": keep-alive\n\n"
        finally:
            await stream.aclose()
        assert service._subscriptions == {}

    asyncio.run(scenario())


# HTTP

def test_get_job_returns_public_job_schema() -> None:
    service = JobService()
    job = service.create("sess-test", "inference")
    with TestClient(create_app(job_service=service)) as client:
        body = client.get(f"/api/v1/jobs/{job.id}").json()
    assert body == body | {"id": job.id, "type": "inference", "state": "queued", "phase": None, "progress": None, "message": "Waiting for execution", "error": None}
    assert body["updated_at"] == job.updated_at.isoformat().replace("+00:00", "Z")


def test_failed_job_answers_200_with_structured_error() -> None:
    service = JobService()
    job = service.create("sess-test", "inference")
    service.mark_running(job.id, phase=JobPhase.INFERENCE, message="Running inference")
    service.mark_failed(job.id, JobError(code="INFERENCE_FAILED", message="Model execution failed.", details={"model_id": "model-a"}))
    with TestClient(create_app(job_service=service)) as client:
        response = client.get(f"/api/v1/jobs/{job.id}")
    assert response.status_code == 200 and response.json()["state"] == "failed"
    assert response.json()["error"] == {"code": "INFERENCE_FAILED", "message": "Model execution failed.", "details": {"model_id": "model-a"}}


@pytest.mark.parametrize(("method", "path"), [("get", ""), ("post", "/cancel"), ("get", "/events")])
def test_unknown_job_returns_not_found(method, path) -> None:
    service = JobService()
    with TestClient(create_app(job_service=service)) as client:
        response = client.request(method, f"/api/v1/jobs/job-missing{path}")
    assert response.status_code == 404
    assert response.json() == {"error": {"code": "JOB_NOT_FOUND", "message": "Job not found.", "details": None}}
    assert service._subscriptions == {}


def test_cancel_job_requests_cancellation_and_is_idempotent() -> None:
    service = JobService()
    job = service.create("sess-test", "inference")
    with TestClient(create_app(job_service=service)) as client:
        first, second = client.post(f"/api/v1/jobs/{job.id}/cancel"), client.post(f"/api/v1/jobs/{job.id}/cancel")
    assert first.status_code == second.status_code == 202
    assert (first.json()["state"], first.json()["message"]) == ("cancelling", "Cancellation requested")
    assert second.json() == first.json()
    assert service.get(job.id).state == JobState.CANCELLING


@pytest.mark.parametrize("state", [JobState.SUCCEEDED, JobState.FAILED, JobState.CANCELLED])
def test_finished_job_cannot_be_cancelled_and_sends_one_event(state) -> None:
    service = JobService()
    job = finished(service, state)
    with TestClient(create_app(job_service=service)) as client:
        cancel = client.post(f"/api/v1/jobs/{job.id}/cancel")
        stream = client.get(f"/api/v1/jobs/{job.id}/events")
        status = client.get(f"/api/v1/jobs/{job.id}")

    assert cancel.status_code == 409
    assert cancel.json() == {"error": {"code": "INVALID_JOB_STATE", "message": "Job cannot be cancelled in its current state.", "details": {"state": state.value}}}
    assert stream.status_code == 200 and stream.headers["content-type"].startswith("text/event-stream")
    assert (stream.headers["cache-control"], stream.headers["x-accel-buffering"]) == ("no-cache", "no")
    assert events(stream.text) == [("job_update", status.json())]
    assert service._subscriptions == {}


async def request_stream(app, job_id, on_event):
    received = asyncio.Queue()
    received.put_nowait({"type": "http.request", "body": b"", "more_body": False})
    messages = []

    async def send(message):
        messages.append(message)
        if message["type"] == "http.response.body" and message.get("body"):
            for event in events(message["body"].decode()):
                on_event(event, received)

    scope = {
        "type": "http", "asgi": {"version": "3.0", "spec_version": "2.3"},
        "http_version": "1.1", "method": "GET", "scheme": "http",
        "path": f"/api/v1/jobs/{job_id}/events", "root_path": "", "query_string": b"",
        "headers": [(b"host", b"testserver")], "server": ("testserver", 80), "client": ("client", 1),
    }
    await asyncio.wait_for(app(scope, received.get, send), timeout=2.0)
    return events(b"".join(message.get("body", b"") for message in messages).decode())


def test_open_stream_delivers_running_progress_and_completion() -> None:
    async def scenario():
        service = JobService()
        job = service.create("sess-test", "inference")

        def update(event, received):
            state = event[1]["state"]
            if state == "queued":
                service.mark_running(job.id, JobPhase.INFERENCE, "Running")
            elif state == "running" and event[1]["progress"] is None:
                service.update_progress(job.id, phase=JobPhase.INFERENCE, progress=0.5, message="Halfway")
                service.mark_succeeded(job.id)

        states = [data["state"] for _, data in await request_stream(create_app(job_service=service), job.id, update)]
        assert states[:2] == ["queued", "running"] and states[-1] == "succeeded"
        assert service._subscriptions == {}

    asyncio.run(scenario())


def test_disconnected_client_releases_subscription_without_cancelling_job() -> None:
    async def scenario():
        service = JobService()
        job = service.create("sess-test", "inference")
        received = await request_stream(create_app(job_service=service), job.id, lambda event, queue: queue.put_nowait({"type": "http.disconnect"}))
        assert len(received) == 1 and job.state == JobState.QUEUED
        assert service._subscriptions == {}

    asyncio.run(scenario())


def test_deleted_job_sends_deletion_event_and_closes_stream() -> None:
    async def scenario():
        service = JobService()
        job = service.create("sess-test", "inference")

        def delete(event, received):
            if event[0] == "job_update":
                service.delete_session(job.session_id)

        received = await request_stream(create_app(job_service=service), job.id, delete)
        assert [name for name, _ in received] == ["job_update", "job_deleted"]
        assert received[-1][1]["error"]["code"] == "JOB_NOT_FOUND"
        assert service._subscriptions == {}

    asyncio.run(scenario())


def test_session_deletion_cancels_job_and_closes_stream(tmp_path) -> None:
    async def scenario():
        app = create_app(temporary_storage=TemporaryStorage(tmp_path / "uploads"))
        session = app.state.session_service.create([])
        job = app.state.job_service.create(session.id, "inference")

        def delete_and_cancel(event, received):
            state = event[1]["state"]
            if state == "queued":
                assert app.state.session_cleanup_service.request_delete(session.id) is True
            elif state == "cancelling":
                app.state.job_service.mark_cancelled(job.id)
                app.state.session_cleanup_service.finalize_pending_deletion(session.id)

        received = await request_stream(app, job.id, delete_and_cancel)
        assert [data["state"] for _, data in received] == ["queued", "cancelling", "cancelled"]
        assert app.state.job_service.get(job.id) is None
        assert app.state.session_service.peek(session.id) is None
        assert app.state.job_service._subscriptions == {}

    asyncio.run(scenario())
