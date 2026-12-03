"""Local UI server: plots the doctor's EDF locally and forwards every other request to the remote API."""

import asyncio
from contextlib import asynccontextmanager, suppress
from pathlib import Path
from shutil import copyfileobj
from uuid import uuid4
from zipfile import ZipFile

import httpx2 as httpx
from starlette.applications import Starlette
from starlette.background import BackgroundTask
from starlette.concurrency import run_in_threadpool
from starlette.middleware.wsgi import WSGIMiddleware
from starlette.responses import FileResponse, JSONResponse, RedirectResponse, Response, StreamingResponse
from starlette.routing import Mount, Route
from starlette.staticfiles import StaticFiles

from sleepwalker.server.core.sessions import SessionService, SessionState
from sleepwalker.server.core.storage import FileTooLargeError, TemporaryStorage
from sleepwalker.server.recording.study import InvalidStudyError, read_study
from sleepwalker.server.results.workspace import InvalidWorkspaceError, WorkspaceLimits, inspect_workspace

from .figures import PlotlyService
from .plots import PlotController, create_dash_app

HERE = Path(__file__).parent
METHODS = ["GET", "HEAD", "POST", "PUT", "PATCH", "DELETE", "OPTIONS"]
HOP_BY_HOP = {"host", "connection", "keep-alive", "transfer-encoding", "upgrade"}


class RevalidatingStaticFiles(StaticFiles):
    """HTML and its modules must be from the same UI version after an update."""

    async def get_response(self, path, scope):
        response = await super().get_response(path, scope)
        response.headers["Cache-Control"] = "no-cache"
        return response


def error(status_code, code, message):
    return JSONResponse({"error": {"code": code, "message": message, "details": None}}, status_code=status_code)


def create_ui_app(api: httpx.AsyncClient, storage: TemporaryStorage):
    """Serve the UI; `api` is a client for the remote API, `storage` holds the local EDF copies."""
    sessions = SessionService()
    plots = PlotController(PlotlyService(sessions))
    dash_app = create_dash_app(plots)

    def forget(session_id):
        sessions.delete(session_id)
        plots.service.delete_session(session_id)
        storage.delete_session(session_id)

    def keep(staging, session_id, sources, edf):
        """Move the staged local copy under the remote session's ID, so the plots find it."""
        (storage.root / staging).rename(storage.root / session_id)
        session = sessions.create([storage.root / session_id / path.relative_to(storage.root / staging) for path in sources], session_id=session_id)
        session.edf, session.state = edf, SessionState.READY

    async def send(request, **content):
        headers = {key: value for key, value in request.headers.items() if key not in HOP_BY_HOP and not (content and key in {"content-length", "content-type"})}
        return await api.send(api.build_request(request.method, request.url.path, params=request.query_params, headers=headers, **(content or {"content": request.stream()})), stream=True)

    async def proxy(request):
        upstream = await send(request)
        headers = {key: value for key, value in upstream.headers.items() if key not in HOP_BY_HOP}
        return StreamingResponse(upstream.aiter_raw(), status_code=upstream.status_code, headers=headers, background=BackgroundTask(upstream.aclose))

    async def stage(request, field, staging, prepare):
        """Keep a local copy of the uploaded file, then send it on; the copy goes if the API refuses it."""
        try:
            form = await request.form(max_files=1)
            paths = await storage.save_files(staging, form.getlist(field))
            sources, edf = await run_in_threadpool(prepare, paths[0])
            with paths[0].open("rb") as file:
                upstream = await send(request, files={field: (paths[0].name, file, "application/octet-stream")})
                await upstream.aread()
        except BaseException:
            storage.delete_session(staging)
            raise
        if upstream.is_error:
            storage.delete_session(staging)
        return upstream, paths[0], sources, edf

    def read_edf(path):
        return [path], read_study([path])

    def extract_study(bundle):
        """Unpack the workspace's EDF next to the bundle, for local plotting."""
        manifest = inspect_workspace(bundle, WorkspaceLimits())
        sources = [bundle.parent / "source" / Path(name).name for name in manifest.source_files]
        sources[0].parent.mkdir()
        with ZipFile(bundle) as archive:
            for name, target in zip(manifest.source_files, sources):
                with archive.open(name) as source, target.open("wb") as copy:
                    copyfileobj(source, copy)
        return sources, read_study(sources)

    async def open_study(request):
        staging = f"sess_{uuid4()}"
        try:
            upstream, _, sources, edf = await stage(request, "files", staging, read_edf)
        except (FileTooLargeError, InvalidStudyError, ValueError) as exc:
            return error(422, "INVALID_STUDY", str(exc))
        if not upstream.is_error:
            keep(staging, upstream.json()["id"], sources, edf)
        return Response(upstream.content, status_code=upstream.status_code, media_type=upstream.headers.get("content-type"))

    async def import_workspace(request):
        staging = f"sess_{uuid4()}"
        try:
            upstream, bundle, sources, edf = await stage(request, "bundle", staging, extract_study)
        except (FileTooLargeError, InvalidStudyError, InvalidWorkspaceError, ValueError) as exc:
            return error(400, "INVALID_BUNDLE", str(exc))
        if not upstream.is_error:
            bundle.unlink()
            keep(staging, upstream.json()["session_id"], sources, edf)
        return Response(upstream.content, status_code=upstream.status_code, media_type=upstream.headers.get("content-type"))

    async def delete_session(request):
        response = await proxy(request)
        forget(request.path_params["session_id"])
        return response

    @asynccontextmanager
    async def lifespan(app):
        with storage.exclusive_access():
            # Local copies are patient data: none outlive the UI process.
            await run_in_threadpool(storage.cleanup_orphan_sessions, set())

            async def reap():
                while True:
                    await asyncio.sleep(30)
                    for session in sessions.list_expired():
                        forget(session.id)
                    await asyncio.to_thread(plots.cleanup)
            task = asyncio.create_task(reap())
            try:
                yield
            finally:
                task.cancel()
                with suppress(asyncio.CancelledError):
                    await task
                plots.clear()
                await api.aclose()
                await run_in_threadpool(storage.cleanup_orphan_sessions, set())

    async def index(request):
        response = FileResponse(HERE / "assets" / "index.html")
        response.headers["Cache-Control"] = "no-store"
        return response

    async def config(request):
        return JSONResponse({"ui": "sleepwalker", "version": 1, "plot": "/ui/plot/"})

    app = Starlette(routes=[
        Route("/", lambda request: RedirectResponse("/ui/")),
        Route("/ui", lambda request: RedirectResponse("/ui/")),
        Route("/ui/", index),
        Route("/ui/config", config),
        Mount("/ui/assets", app=RevalidatingStaticFiles(directory=HERE / "assets")),
        Mount("/ui/plot", app=WSGIMiddleware(dash_app.server)),
        Route("/api/v1/sessions", open_study, methods=["POST"]),
        Route("/api/v1/sessions/import", import_workspace, methods=["POST"]),
        Route("/api/v1/sessions/{session_id}", delete_session, methods=["DELETE"]),
        Route("/{path:path}", proxy, methods=METHODS),
    ], lifespan=lifespan, exception_handlers={httpx.TransportError: lambda request, exc: error(502, "API_UNAVAILABLE", f"Sleepwalker server at {api.base_url} is not reachable: {exc!r}")})
    app.state.plots = plots
    app.state.dash = dash_app
    return app
