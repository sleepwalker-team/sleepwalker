"""FastAPI dependencies shared by the routes."""

from concurrent.futures import ThreadPoolExecutor
from typing import Annotated

from fastapi import Depends, Path, Request, params

from ..core.jobs import JobExecutor, JobService
from ..core.lifecycle import SessionCleanupService
from ..core.sessions import Session, SessionService, SessionState
from ..core.storage import TemporaryStorage
from ..inference.catalog import ModelCatalog
from ..inference.runner import InferenceRunner
from ..results.annotations import AnnotationService
from ..results.exports import ExportService
from ..results.predictions import PredictionStore
from ..results.workspace import WorkspaceImportService
from .errors import conflict, not_found


def from_state(name: str) -> params.Depends:
    def dependency(request: Request):
        return getattr(request.app.state, name)

    return Depends(dependency)


Corrections = Annotated[AnnotationService, from_state("annotation_service")]
Catalog = Annotated[ModelCatalog, from_state("model_catalog")]
Cleanup = Annotated[SessionCleanupService, from_state("session_cleanup_service")]
Executor = Annotated[JobExecutor, from_state("job_executor")]
Exports = Annotated[ExportService, from_state("export_service")]
Importer = Annotated[WorkspaceImportService, from_state("workspace_import_service")]
Inference = Annotated[InferenceRunner | None, from_state("inference_runner")]
InferenceQueue = Annotated[ThreadPoolExecutor, from_state("inference_queue")]
Jobs = Annotated[JobService, from_state("job_service")]
Predictions = Annotated[PredictionStore, from_state("prediction_store")]
Sessions = Annotated[SessionService, from_state("session_service")]
Storage = Annotated[TemporaryStorage, from_state("temporary_storage")]


def require_session(session_id: Annotated[str, Path()], sessions: Sessions) -> Session:
    session = sessions.get(session_id)
    if session is None:
        raise not_found("SESSION_NOT_FOUND", "Session not found.")
    return session


SessionDep = Annotated[Session, Depends(require_session)]


def require_ready(session: Session, purpose: str) -> None:
    if session.state != SessionState.READY:
        raise conflict("INVALID_SESSION_STATE", f"Session is not ready for {purpose}.", {"state": session.state.value})
