from __future__ import annotations

import json
import os
import re
import inspect
from pathlib import Path
from typing import Any, Callable
from urllib.parse import quote

from fastapi import (
    APIRouter,
    Depends,
    FastAPI,
    File,
    HTTPException,
    Request,
    Response,
    UploadFile,
)
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, JSONResponse

from api.deployment import DeploymentState, cors_allow_origin_regex
from api.frontend_delivery import FrontendAssets
from api.feedback import FeedbackEmailResolver, FeedbackStore, install_feedback_routes
from api.auth import RequestIdentity, TokenVerifier, local_request_identity, request_identity_dependency
from api.runtime import (
    CancellationRestoreError,
    ModelReplacementRequiredError,
    ReportAgentApiRuntime,
    StaleInterruptError,
    ThreadAlreadyRunningError,
    ThreadAwaitingReviewError,
)
from api.schemas import (
    ApiThreadState,
    DeploymentStatus,
    PublicAppConfig,
    ReadinessStatus,
    AttachmentUploadResult,
    CompletedAnalysisResult,
    ConversationHistoryResponse,
    CreateThreadRequest,
    CreateThreadResponse,
    DatasetPreview,
    DatasetProvenance,
    DatasetSchemaResponse,
    ResetThreadResponse,
    RenameConversationRequest,
    ResumeInterruptRequest,
    ResumeInterruptAccepted,
    RuntimeInfo,
    RuntimeOptions,
    SubmitMessageRequest,
    TablePreview,
)
from utils.attachment_artifacts import AttachmentError, AttachmentLimits
from utils.review_interrupts import InvalidInterruptDecisionError


_UPLOAD_READ_CHUNK_BYTES = 1024 * 1024
_MULTIPART_OVERHEAD_BYTES = 1024 * 1024


class _RequestBodyTooLarge(Exception):
    pass


def _content_disposition(disposition: str, filename: str) -> str:
    clean = "".join(
        character
        for character in filename
        if character not in {"\x00", "\r", "\n"}
    )
    ascii_fallback = "".join(
        character if 32 <= ord(character) < 127 and character not in {'"', "\\"}
        else "_"
        for character in clean
    ) or "attachment"
    return (
        f'{disposition}; filename="{ascii_fallback}"; '
        f"filename*=UTF-8''{quote(clean, safe='')}"
    )


class AttachmentRequestBodyLimitMiddleware:
    def __init__(
        self, app: Any, *, max_bytes: int, authorize_upload: Callable | None = None,
    ) -> None:
        self.app = app
        self.max_bytes = max_bytes
        self.authorize_upload = authorize_upload

    async def __call__(self, scope, receive, send) -> None:
        is_attachment_upload = (
            scope.get("type") == "http"
            and scope.get("method") == "POST"
            and str(scope.get("path") or "").endswith("/attachments")
        )
        if not is_attachment_upload:
            await self.app(scope, receive, send)
            return

        headers = {
            key.lower(): value
            for key, value in list(scope.get("headers") or [])
        }
        if self.authorize_upload is not None:
            try:
                self.authorize_upload(scope, headers)
            except HTTPException as exc:
                response = JSONResponse(
                    status_code=exc.status_code, content={"detail": exc.detail},
                )
                await response(scope, receive, send)
                return
        declared_length = headers.get(b"content-length")
        if declared_length is not None:
            try:
                if int(declared_length) > self.max_bytes:
                    response = JSONResponse(
                        status_code=413,
                        content={"detail": "Attachment request body is too large"},
                    )
                    await response(scope, receive, send)
                    return
            except ValueError:
                pass

        received = 0
        response_started = False

        async def limited_receive():
            nonlocal received
            message = await receive()
            received += len(message.get("body") or b"")
            if received > self.max_bytes:
                raise _RequestBodyTooLarge
            return message

        async def tracked_send(message):
            nonlocal response_started
            if message.get("type") == "http.response.start":
                response_started = True
            await send(message)

        try:
            await self.app(scope, limited_receive, tracked_send)
        except _RequestBodyTooLarge:
            if response_started:
                raise
            response = JSONResponse(
                status_code=413,
                content={"detail": "Attachment request body is too large"},
            )
            await response(scope, receive, send)


async def _read_bounded_attachment_uploads(
    files: list[UploadFile],
    limits: AttachmentLimits,
) -> list[tuple[str, str, bytes]]:
    if len(files) > limits.max_files_per_message:
        raise AttachmentError(
            "TOO_MANY_FILES",
            "upload exceeds the configured attachment count limit",
        )
    uploads: list[tuple[str, str, bytes]] = []
    aggregate_bytes = 0
    try:
        for upload in files:
            content = bytearray()
            while True:
                chunk = await upload.read(_UPLOAD_READ_CHUNK_BYTES)
                if not chunk:
                    break
                content.extend(chunk)
                aggregate_bytes += len(chunk)
                if len(content) > limits.max_bytes:
                    raise AttachmentError(
                        "FILE_TOO_LARGE",
                        (
                            f"{upload.filename or 'attachment'} exceeds the "
                            "configured attachment size limit"
                        ),
                    )
                if aggregate_bytes > limits.max_message_bytes:
                    raise AttachmentError(
                        "MESSAGE_ATTACHMENTS_TOO_LARGE",
                        "upload exceeds the configured total attachment size limit",
                    )
            uploads.append(
                (
                    upload.filename or "attachment",
                    upload.content_type or "",
                    bytes(content),
                )
            )
        return uploads
    finally:
        for upload in files:
            await upload.close()


def create_app(
    runtime: ReportAgentApiRuntime,
    *,
    provider_api_key: str = "server-managed",
    token_verifier: TokenVerifier | None = None,
    public_config: PublicAppConfig | None = None,
    deployment_state: DeploymentState | None = None,
    static_dir: Path | None = None,
    static_releases_dir: Path | None = None,
    cors_origin_regex: str | None = None,
    feedback_store: FeedbackStore | None = None,
    feedback_email_resolver: FeedbackEmailResolver | None = None,
) -> FastAPI:
    app = FastAPI(title="RePORT Agent API")
    require_identity = (
        request_identity_dependency(token_verifier)
        if token_verifier is not None
        else local_request_identity
    )
    public_config = public_config or PublicAppConfig(auth_mode="local", provider_key_required=False)
    deployment_state = deployment_state or DeploymentState.from_environ(os.environ)
    attachment_limits = runtime.attachment_limits
    install_feedback_routes(app, require_identity, feedback_store, feedback_email_resolver)

    @app.middleware("http")
    async def reject_unsafe_requests_during_maintenance(request: Request, call_next) -> Response:
        if (
            deployment_state.maintenance_enabled()
            and request.method not in {"GET", "HEAD", "OPTIONS"}
        ):
            return JSONResponse(
                status_code=503,
                headers={"Retry-After": "30"},
                content={"detail": {"code": "DEPLOYMENT_MAINTENANCE"}},
            )
        return await call_next(request)

    def authorize_upload(scope, headers) -> None:
        match = re.fullmatch(r"/api/threads/([^/]+)/attachments", scope.get("path", ""))
        if match is None:
            return
        identity = require_identity(
            authorization=headers.get(b"authorization", b"").decode("latin-1") or None,
            x_epi_session_id=headers.get(b"x-epi-session-id", b"").decode("latin-1") or None,
        )
        try:
            runtime.authorize_thread(identity, match.group(1))
        except KeyError as exc:
            raise HTTPException(status_code=404, detail="Conversation not found") from exc

    app.add_middleware(
        AttachmentRequestBodyLimitMiddleware,
        authorize_upload=authorize_upload if token_verifier is not None else None,
        max_bytes=(
            attachment_limits.max_message_bytes
            + _MULTIPART_OVERHEAD_BYTES
        ),
    )

    def provider_key_for_work(
        identity: RequestIdentity,
        thread_id: str,
    ) -> str:
        try:
            runtime.authorize_thread(identity, thread_id)
        except KeyError as exc:
            raise HTTPException(
                status_code=404,
                detail="Conversation not found",
            ) from exc
        return provider_api_key

    app.add_middleware(
        CORSMiddleware,
        allow_origin_regex=cors_origin_regex or cors_allow_origin_regex(),
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
    )

    @app.get("/api/health")
    def health() -> dict[str, str]:
        return {"status": "ok"}

    @app.get("/api/readiness", response_model=ReadinessStatus)
    def readiness() -> ReadinessStatus | JSONResponse:
        maintenance = deployment_state.maintenance_enabled()
        status = ReadinessStatus(
            status="maintenance" if maintenance else "ready",
            release_id=deployment_state.release_id,
        )
        if maintenance:
            return JSONResponse(status_code=503, content=status.model_dump())
        return status

    @app.get("/api/ops/deployment-status", response_model=DeploymentStatus)
    def deployment_status() -> DeploymentStatus:
        maintenance = deployment_state.maintenance_enabled()
        return DeploymentStatus(
            status="maintenance" if maintenance else "ready",
            release_id=deployment_state.release_id,
            maintenance=maintenance,
            active_runs=runtime.active_run_count(),
        )

    @app.get("/api/public-config", response_model=PublicAppConfig)
    def get_public_config() -> PublicAppConfig:
        return public_config

    api = APIRouter(dependencies=[Depends(require_identity)])

    @api.delete("/api/session", status_code=204)
    def release_session(identity: RequestIdentity = Depends(require_identity)) -> Response:
        runtime.release_session(identity.owner_user_id, identity.session_id)
        return Response(status_code=204)

    @api.get("/api/conversations", response_model=ConversationHistoryResponse)
    def list_conversations(
        identity: RequestIdentity = Depends(require_identity),
    ) -> ConversationHistoryResponse:
        return ConversationHistoryResponse(
            items=[item.__dict__ for item in runtime.list_conversations(identity)]
        )

    @api.patch("/api/conversations/{thread_id}")
    def rename_conversation(
        thread_id: str,
        request: RenameConversationRequest,
        identity: RequestIdentity = Depends(require_identity),
    ):
        record = runtime.rename_conversation(identity, thread_id, request.title)
        if record is None:
            raise HTTPException(status_code=404, detail="Conversation not found")
        return record

    @api.post("/api/conversations/{thread_id}/open")
    def open_conversation(
        thread_id: str,
        identity: RequestIdentity = Depends(require_identity),
    ):
        record = runtime.open_conversation(identity, thread_id)
        if record is None:
            raise HTTPException(status_code=404, detail="Conversation not found")
        return record

    @api.post("/api/conversations/{thread_id}/archive")
    def archive_conversation(
        thread_id: str,
        identity: RequestIdentity = Depends(require_identity),
    ):
        try:
            record = runtime.archive_conversation(identity, thread_id)
        except (
            ThreadAlreadyRunningError,
            ThreadAwaitingReviewError,
        ) as exc:
            raise HTTPException(status_code=409, detail=str(exc)) from exc
        if record is None:
            raise HTTPException(status_code=404, detail="Conversation not found")
        return record

    @api.post("/api/conversations/{thread_id}/restore")
    def restore_conversation(
        thread_id: str,
        identity: RequestIdentity = Depends(require_identity),
    ):
        try:
            record = runtime.restore_conversation(identity, thread_id)
        except (
            ThreadAlreadyRunningError,
            ThreadAwaitingReviewError,
        ) as exc:
            raise HTTPException(status_code=409, detail=str(exc)) from exc
        if record is None:
            raise HTTPException(status_code=404, detail="Conversation not found")
        return record

    @api.delete("/api/conversations/{thread_id}", status_code=204)
    def delete_conversation(
        thread_id: str,
        identity: RequestIdentity = Depends(require_identity),
    ) -> Response:
        try:
            deleted = runtime.delete_conversation(identity, thread_id)
        except (ThreadAlreadyRunningError, ThreadAwaitingReviewError) as exc:
            raise HTTPException(status_code=409, detail=str(exc)) from exc
        if not deleted:
            raise HTTPException(status_code=404, detail="Conversation not found")
        return Response(status_code=204)

    @api.post("/api/threads")
    def create_thread(
        request: CreateThreadRequest | None = None,
        identity: RequestIdentity = Depends(require_identity),
    ) -> CreateThreadResponse:
        settings = {"model_name": request.model_name} if request and request.model_name else None
        try:
            return CreateThreadResponse(thread_id=runtime.create_thread(identity, settings))
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    @api.get("/api/runtime")
    def runtime_info(
        _identity: RequestIdentity = Depends(require_identity),
    ) -> RuntimeInfo:
        return runtime.runtime_info()

    @api.get("/api/runtime/options")
    def runtime_options(
        _identity: RequestIdentity = Depends(require_identity),
    ) -> RuntimeOptions:
        return runtime.runtime_options()

    @api.get("/api/threads/{thread_id}/state")
    def get_thread_state(
        thread_id: str,
        identity: RequestIdentity = Depends(require_identity),
    ) -> ApiThreadState:
        try:
            return runtime.state(
                identity,
                thread_id,
                # Omitting the context keeps state projection read-only: the
                # runtime neither builds a graph nor recovers pending nodes.
                provider_api_key=(
                    None if deployment_state.maintenance_enabled() else provider_api_key
                ),
            )
        except KeyError as exc:
            raise HTTPException(status_code=404, detail="Conversation not found") from exc

    @api.post(
        "/api/threads/{thread_id}/attachments",
        response_model=AttachmentUploadResult,
    )
    async def stage_attachments(
        thread_id: str,
        http_request: Request,
        files: list[UploadFile] = File(...),
        identity: RequestIdentity = Depends(require_identity),
    ) -> AttachmentUploadResult:
        try:
            runtime.authorize_thread(identity, thread_id)
            declared_length = http_request.headers.get("content-length")
            try:
                content_length = (
                    int(declared_length)
                    if declared_length is not None
                    else None
                )
            except ValueError:
                content_length = None
            if (
                content_length is not None
                and content_length
                > attachment_limits.max_message_bytes + _MULTIPART_OVERHEAD_BYTES
            ):
                raise HTTPException(
                    status_code=413,
                    detail="Attachment request body is too large",
                )
            uploads = await _read_bounded_attachment_uploads(
                files,
                runtime.attachment_limits,
            )
            return runtime.stage_attachments(identity, thread_id, uploads)
        except KeyError as exc:
            raise HTTPException(status_code=404, detail="Conversation not found") from exc
        except AttachmentError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    @api.delete(
        "/api/threads/{thread_id}/attachments/{attachment_id}",
        status_code=204,
    )
    def discard_staged_attachment(
        thread_id: str,
        attachment_id: str,
        identity: RequestIdentity = Depends(require_identity),
    ) -> Response:
        try:
            runtime.discard_staged_attachment(identity, thread_id, attachment_id)
        except KeyError as exc:
            raise HTTPException(status_code=404, detail="Conversation not found") from exc
        except AttachmentError as exc:
            status_code = 404 if exc.code == "ATTACHMENT_NOT_FOUND" else 400
            raise HTTPException(status_code=status_code, detail=str(exc)) from exc
        return Response(status_code=204)

    @api.get("/api/threads/{thread_id}/attachments/{attachment_id}")
    def get_conversation_attachment(
        thread_id: str,
        attachment_id: str,
        identity: RequestIdentity = Depends(require_identity),
    ) -> Response:
        try:
            artifact = runtime.conversation_attachment_bytes(
                identity,
                thread_id,
                attachment_id,
            )
        except KeyError as exc:
            raise HTTPException(status_code=404, detail="Attachment not found") from exc
        return Response(
            content=artifact.content,
            media_type=artifact.mime,
            headers={
                "Content-Disposition": _content_disposition(
                    "inline",
                    artifact.filename,
                ),
            },
        )

    @api.get(
        "/api/threads/{thread_id}/datasets/{dataset_id}/preview",
        response_model=DatasetPreview,
    )
    def dataset_preview(
        thread_id: str,
        dataset_id: str,
        limit: int = 100,
        identity: RequestIdentity = Depends(require_identity),
    ) -> DatasetPreview:
        try:
            return runtime.dataset_preview(identity, thread_id, dataset_id, limit=limit)
        except KeyError as exc:
            raise HTTPException(status_code=404, detail="Dataset not found") from exc
        except FileNotFoundError as exc:
            raise HTTPException(
                status_code=404,
                detail="Dataset file not found",
            ) from exc

    @api.get(
        "/api/threads/{thread_id}/datasets/{dataset_id}/schema",
        response_model=DatasetSchemaResponse,
    )
    def dataset_schema(
        thread_id: str,
        dataset_id: str,
        identity: RequestIdentity = Depends(require_identity),
    ) -> DatasetSchemaResponse:
        try:
            return runtime.dataset_schema(identity, thread_id, dataset_id)
        except KeyError as exc:
            raise HTTPException(status_code=404, detail="Dataset not found") from exc
        except FileNotFoundError as exc:
            raise HTTPException(
                status_code=404,
                detail="Dataset file not found",
            ) from exc

    @api.get(
        "/api/threads/{thread_id}/datasets/{dataset_id}/provenance",
        response_model=DatasetProvenance,
        response_model_exclude_none=True,
    )
    def dataset_provenance(
        thread_id: str,
        dataset_id: str,
        identity: RequestIdentity = Depends(require_identity),
    ) -> DatasetProvenance:
        try:
            return runtime.dataset_provenance(identity, thread_id, dataset_id)
        except KeyError as exc:
            raise HTTPException(status_code=404, detail="Dataset not found") from exc
        except ValueError as exc:
            raise HTTPException(status_code=409, detail=str(exc)) from exc

    @api.get(
        "/api/threads/{thread_id}/analysis-runs/{analysis_id}",
        response_model=CompletedAnalysisResult,
    )
    def analysis_result(
        thread_id: str,
        analysis_id: str,
        identity: RequestIdentity = Depends(require_identity),
    ) -> CompletedAnalysisResult:
        try:
            return runtime.analysis_result(identity, thread_id, analysis_id)
        except KeyError as exc:
            raise HTTPException(status_code=404, detail="Analysis result not found") from exc
        except ValueError as exc:
            raise HTTPException(status_code=409, detail=str(exc)) from exc

    @api.get("/api/threads/{thread_id}/datasets/{dataset_id}/download")
    def dataset_download(
        thread_id: str,
        dataset_id: str,
        identity: RequestIdentity = Depends(require_identity),
    ) -> Response:
        try:
            content = runtime.dataset_csv_bytes(identity, thread_id, dataset_id)
        except KeyError as exc:
            raise HTTPException(status_code=404, detail="Dataset not found") from exc
        except FileNotFoundError as exc:
            raise HTTPException(
                status_code=404,
                detail="Dataset file not found",
            ) from exc
        return Response(
            content=content,
            media_type="text/csv",
            headers={
                "Content-Disposition": f'attachment; filename="{dataset_id}.csv"',
            },
        )

    @api.get("/api/threads/{thread_id}/artifacts/{artifact_id}")
    def file_artifact(
        thread_id: str,
        artifact_id: str,
        identity: RequestIdentity = Depends(require_identity),
    ) -> Response:
        try:
            artifact = runtime.file_artifact_bytes(identity, thread_id, artifact_id)
        except KeyError as exc:
            raise HTTPException(status_code=404, detail="Artifact not found") from exc
        except FileNotFoundError as exc:
            raise HTTPException(
                status_code=404,
                detail="Artifact file not found",
            ) from exc
        return Response(
            content=artifact.content,
            media_type=artifact.mime,
            headers={
                "Content-Disposition": _content_disposition(
                    "inline",
                    artifact.filename,
                ),
            },
        )

    @api.get(
        "/api/threads/{thread_id}/artifacts/{artifact_id}/table-preview",
        response_model=TablePreview,
    )
    def table_preview(
        thread_id: str,
        artifact_id: str,
        limit: int = 100,
        identity: RequestIdentity = Depends(require_identity),
    ) -> TablePreview:
        try:
            return runtime.table_preview(identity, thread_id, artifact_id, limit=limit)
        except KeyError as exc:
            raise HTTPException(status_code=404, detail="Table artifact not found") from exc
        except ValueError as exc:
            raise HTTPException(status_code=422, detail=str(exc)) from exc

    @api.post("/api/threads/{thread_id}/messages")
    def submit_message(
        thread_id: str,
        request: SubmitMessageRequest,
        identity: RequestIdentity = Depends(require_identity),
    ) -> ApiThreadState:
        provider_key = provider_key_for_work(identity, thread_id)
        try:
            runtime.submit_message(
                identity,
                thread_id,
                request.text,
                request.attachment_ids,
                request.model_name,
                provider_api_key=provider_key,
            )
        except KeyError as exc:
            raise HTTPException(status_code=404, detail="Conversation not found") from exc
        except (
            ThreadAlreadyRunningError,
            ThreadAwaitingReviewError,
            ModelReplacementRequiredError,
        ) as exc:
            raise HTTPException(status_code=409, detail=str(exc)) from exc
        except AttachmentError as exc:
            status_code = 404 if exc.code == "ATTACHMENT_NOT_FOUND" else 400
            raise HTTPException(status_code=status_code, detail=str(exc)) from exc
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        return runtime.state(identity, thread_id)

    @api.post("/api/threads/{thread_id}/cancel")
    def cancel_run(
        thread_id: str,
        identity: RequestIdentity = Depends(require_identity),
    ) -> ApiThreadState:
        try:
            if token_verifier is not None:
                runtime.authorize_thread(identity, thread_id)
            cancel_run_parameters = inspect.signature(runtime.cancel_run).parameters
            if len(cancel_run_parameters) == 1:
                return runtime.cancel_run(thread_id)
            return runtime.cancel_run(identity, thread_id)
        except KeyError as exc:
            raise HTTPException(status_code=404, detail="Conversation not found") from exc
        except CancellationRestoreError as exc:
            raise HTTPException(
                status_code=409,
                detail={
                    "code": "CANCELLATION_RESTORE_FAILED",
                    "message": str(exc),
                },
            ) from exc

    @api.post("/api/threads/{thread_id}/interrupts/{interrupt_id}/resume", status_code=202)
    def resume_interrupt(
        thread_id: str,
        interrupt_id: str,
        request: ResumeInterruptRequest,
        identity: RequestIdentity = Depends(require_identity),
    ) -> ResumeInterruptAccepted:
        provider_key = provider_key_for_work(identity, thread_id)
        try:
            runtime.resume_interrupt(
                identity,
                thread_id,
                interrupt_id,
                request.model_dump(exclude_defaults=True),
                provider_api_key=provider_key,
            )
        except KeyError as exc:
            raise HTTPException(status_code=404, detail="Conversation not found") from exc
        except ThreadAlreadyRunningError as exc:
            raise HTTPException(status_code=409, detail=str(exc)) from exc
        except InvalidInterruptDecisionError as exc:
            raise HTTPException(status_code=422, detail=str(exc)) from exc
        except StaleInterruptError as exc:
            raise HTTPException(status_code=409, detail=str(exc)) from exc
        return ResumeInterruptAccepted(thread_id=thread_id, interrupt_id=interrupt_id)

    @api.post("/api/threads/{thread_id}/reset")
    def reset_thread(
        thread_id: str,
        identity: RequestIdentity = Depends(require_identity),
    ) -> ResetThreadResponse:
        try:
            return ResetThreadResponse(thread_id=runtime.reset(identity, thread_id))
        except KeyError as exc:
            raise HTTPException(status_code=404, detail="Conversation not found") from exc

    @api.get("/api/threads/{thread_id}/export")
    def export_thread(
        thread_id: str,
        identity: RequestIdentity = Depends(require_identity),
    ) -> Response:
        try:
            content = json.dumps(runtime.export_thread(identity, thread_id), indent=2).encode("utf-8")
        except KeyError as exc:
            raise HTTPException(status_code=404, detail="Conversation not found") from exc
        return Response(
            content=content,
            media_type="application/json",
            headers={
                "Content-Disposition": f'attachment; filename="{thread_id}-thread.json"',
            },
        )

    @api.get("/api/threads/{thread_id}/export.zip")
    def export_thread_archive(
        thread_id: str,
        identity: RequestIdentity = Depends(require_identity),
    ) -> Response:
        try:
            content = runtime.export_thread_archive(identity, thread_id)
        except KeyError as exc:
            raise HTTPException(status_code=404, detail="Conversation not found") from exc
        return Response(
            content=content,
            media_type="application/zip",
            headers={
                "Content-Disposition": f'attachment; filename="{thread_id}-thread.zip"',
            },
        )

    app.include_router(api)
    _mount_static_frontend(app, static_dir, static_releases_dir=static_releases_dir)

    return app


def _mount_static_frontend(
    app: FastAPI,
    static_dir: str | Path | None,
    *,
    static_releases_dir: Path | None = None,
) -> None:
    if static_dir is None:
        return

    root = Path(static_dir)
    index_path = root / "index.html"
    if not index_path.exists():
        return

    assets_path = root / "assets"
    if assets_path.exists():
        app.mount(
            "/assets",
            FrontendAssets(directory=assets_path, releases_dir=static_releases_dir),
            name="frontend-assets",
        )

    @app.get("/", include_in_schema=False)
    def frontend_index() -> FileResponse:
        return FileResponse(index_path, headers={"Cache-Control": "no-cache"})

    @app.get("/{frontend_path:path}", include_in_schema=False)
    def frontend_route(frontend_path: str) -> FileResponse:
        if frontend_path == "api" or frontend_path.startswith("api/"):
            raise HTTPException(status_code=404, detail="Not Found")
        return FileResponse(index_path, headers={"Cache-Control": "no-cache"})
