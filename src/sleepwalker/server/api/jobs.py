import asyncio
from collections.abc import AsyncIterator

from fastapi import APIRouter, status
from fastapi.responses import StreamingResponse
from pydantic import TypeAdapter
from starlette.background import BackgroundTask

from ..core.jobs import TERMINAL_STATES, Job, JobError, JobService, JobSubscription
from .deps import Jobs
from .errors import conflict, not_found
from .schemas import ErrorResponse

router = APIRouter(prefix="/api/v1/jobs", tags=["jobs"])


JOB_JSON = TypeAdapter(Job)


def job_not_found():
    return not_found("JOB_NOT_FOUND", "Job not found.")


@router.get("/{job_id}", response_model=Job)
def get_job(job_id: str, jobs: Jobs) -> Job:
    job = jobs.snapshot(job_id)
    if job is None:
        raise job_not_found()
    return job


async def stream_job_events(job_id: str, jobs: JobService, subscription: JobSubscription, heartbeat_seconds: float = 15.0) -> AsyncIterator[str]:
    try:
        while True:
            try:
                job = await asyncio.wait_for(subscription.get(), timeout=heartbeat_seconds)
            except asyncio.TimeoutError:
                yield ": keep-alive\n\n" #so that proxys do not close empty connection
                continue

            if job is None:
                error = ErrorResponse(error=JobError(code="JOB_NOT_FOUND", message="Job was deleted.", details={"job_id": job_id}))
                yield f"event: job_deleted\ndata: {error.model_dump_json()}\n\n"
                return

            yield f"event: job_update\ndata: {JOB_JSON.dump_json(job).decode()}\n\n"
            if job.state in TERMINAL_STATES:
                return
    finally:
        jobs.unsubscribe(job_id, subscription)


@router.get("/{job_id}/events", response_class=StreamingResponse, responses={200: {"content": {"text/event-stream": {"schema": {"type": "string"}}}}, 404: {"model": ErrorResponse}})
async def get_job_events(job_id: str, jobs: Jobs) -> StreamingResponse:
    try:
        subscription = jobs.subscribe(job_id)
    except KeyError as exc:
        raise job_not_found() from exc

    # The background task unsubscribes a client that disconnects before streaming starts, since the generator's cleanup never runs then.
    return StreamingResponse(stream_job_events(job_id, jobs, subscription), media_type="text/event-stream", headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"}, background=BackgroundTask(jobs.unsubscribe, job_id, subscription))


@router.post("/{job_id}/cancel", response_model=Job, status_code=status.HTTP_202_ACCEPTED)
def cancel_job(job_id: str, jobs: Jobs) -> Job:
    try:
        return jobs.request_cancel(job_id)
    except KeyError as exc:
        raise job_not_found() from exc
    except ValueError as exc:
        job = jobs.get(job_id)
        details = {"state": job.state.value} if job is not None else None
        raise conflict("INVALID_JOB_STATE", "Job cannot be cancelled in its current state.", details) from exc
