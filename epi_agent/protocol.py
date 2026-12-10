from __future__ import annotations

from dataclasses import dataclass
from copy import deepcopy
import json
import re
from typing import TYPE_CHECKING, Any, Literal, Protocol

from pydantic import BaseModel
from utils.user_storage import ThreadStorageScope

if TYPE_CHECKING:
    from epi_agent.studies import StudyBundle, StudyRegistry
    from graph.conversation_schema import ReviewDecisionFields


_TOOL_NAME_PATTERN = re.compile(r"^[a-zA-Z0-9_-]{1,64}$")


def _inline_local_json_schema_references(
    schema: dict[str, Any],
) -> dict[str, Any]:
    definitions = schema.get("$defs")
    if not isinstance(definitions, dict):
        return deepcopy(schema)

    unresolved_cycle = False

    def expand(value: Any, active: frozenset[str]) -> Any:
        nonlocal unresolved_cycle
        if isinstance(value, list):
            return [expand(item, active) for item in value]
        if not isinstance(value, dict):
            return deepcopy(value)

        reference = value.get("$ref")
        prefix = "#/$defs/"
        if isinstance(reference, str) and reference.startswith(prefix):
            definition_name = reference.removeprefix(prefix)
            definition = definitions.get(definition_name)
            if isinstance(definition, dict):
                if reference in active:
                    unresolved_cycle = True
                    return deepcopy(value)
                expanded = expand(definition, active | {reference})
                if isinstance(expanded, dict):
                    expanded.update(
                        {
                            key: expand(item, active)
                            for key, item in value.items()
                            if key != "$ref"
                        }
                    )
                return expanded

        return {
            key: expand(item, active)
            for key, item in value.items()
            if key != "$defs"
        }

    flattened = expand(schema, frozenset())
    if unresolved_cycle and isinstance(flattened, dict):
        flattened["$defs"] = deepcopy(definitions)
    return flattened


@dataclass(frozen=True)
class ToolSpec:
    name: str
    description: str
    args_model: type[BaseModel]
    read_only: bool = True
    interrupting: bool = False
    evidence_capabilities: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        if _TOOL_NAME_PATTERN.fullmatch(self.name) is None:
            raise ValueError(
                "Tool name must match ^[a-zA-Z0-9_-]{1,64}$"
            )

    def model_schema(
        self,
        *,
        inline_local_references: bool = False,
    ) -> dict[str, Any]:
        parameters = self.args_model.model_json_schema()
        if inline_local_references:
            parameters = _inline_local_json_schema_references(parameters)
        return {
            "type": "function",
            "function": {
                "name": self.name,
                "description": self.description,
                "parameters": parameters,
            },
        }


@dataclass(frozen=True)
class ArtifactRef:
    id: str
    kind: str
    version: int


@dataclass(frozen=True)
class ToolTerminalControl:
    status: Literal["cancelled", "completed"]
    reason: str


@dataclass(frozen=True)
class ToolResult:
    message: str
    artifacts: tuple[ArtifactRef, ...] = ()
    output_artifacts: tuple[ArtifactRef, ...] = ()
    terminal_control: ToolTerminalControl | None = None
    review_feedback_entry: dict[str, Any] | None = None
    clarification_exchange: dict[str, str] | None = None
    conversation_review_decision: ReviewDecisionFields | None = None


_MAX_MODEL_TOOL_MESSAGE_CHARS = 12_000
_MAX_MODEL_ARTIFACT_REFS = 100
_MAX_MODEL_ARTIFACT_REF_FIELD_CHARS = 512
_MAX_MODEL_ARTIFACT_VERSION = (2**63) - 1


def _model_artifact_ref(reference: ArtifactRef) -> dict[str, Any] | None:
    if (
        not isinstance(reference.id, str)
        or not reference.id
        or len(reference.id) > _MAX_MODEL_ARTIFACT_REF_FIELD_CHARS
        or not isinstance(reference.kind, str)
        or not reference.kind
        or len(reference.kind) > _MAX_MODEL_ARTIFACT_REF_FIELD_CHARS
        or type(reference.version) is not int
        or reference.version < 1
        or reference.version > _MAX_MODEL_ARTIFACT_VERSION
    ):
        return None
    return {
        "id": reference.id,
        "kind": reference.kind,
        "version": reference.version,
    }


def _serialize_model_tool_payload(
    *,
    artifacts: list[dict[str, Any]],
    message: str,
) -> str:
    return json.dumps(
        {
            "artifacts": artifacts,
            "message": message,
        },
        ensure_ascii=True,
        separators=(",", ":"),
        sort_keys=True,
    )


def _is_json_message(message: str) -> bool:
    try:
        json.loads(message)
    except (TypeError, ValueError):
        return False
    return True


def _structured_message_overflow_notice(
    message: str,
    *,
    artifact_available: bool,
) -> str:
    return json.dumps(
        {
            "artifact_available": artifact_available,
            "code": "MODEL_TOOL_MESSAGE_TOO_LARGE",
            "original_char_count": len(message),
        },
        ensure_ascii=True,
        separators=(",", ":"),
        sort_keys=True,
    )


def serialize_tool_result(result: ToolResult) -> str:
    """Render a bounded model observation without opening artifact contents."""

    artifacts: list[dict[str, Any]] = []
    for reference in result.artifacts[:_MAX_MODEL_ARTIFACT_REFS]:
        candidate = _model_artifact_ref(reference)
        if candidate is None:
            continue
        serialized = _serialize_model_tool_payload(
            artifacts=[*artifacts, candidate],
            message="...",
        )
        if len(serialized) <= _MAX_MODEL_TOOL_MESSAGE_CHARS:
            artifacts.append(candidate)

    if _is_json_message(result.message):
        complete_artifacts = list(artifacts)
        while True:
            serialized = _serialize_model_tool_payload(
                artifacts=complete_artifacts,
                message=result.message,
            )
            if len(serialized) <= _MAX_MODEL_TOOL_MESSAGE_CHARS:
                return serialized
            if not complete_artifacts:
                break
            complete_artifacts.pop()

        notice_artifacts = list(artifacts)
        while True:
            notice = _structured_message_overflow_notice(
                result.message,
                artifact_available=bool(notice_artifacts),
            )
            serialized = _serialize_model_tool_payload(
                artifacts=notice_artifacts,
                message=notice,
            )
            if len(serialized) <= _MAX_MODEL_TOOL_MESSAGE_CHARS:
                return serialized
            notice_artifacts.pop()

    message_limit = min(
        len(result.message),
        _MAX_MODEL_TOOL_MESSAGE_CHARS,
    )
    message = result.message[:message_limit]
    if message_limit < len(result.message):
        message += "..."
    serialized = _serialize_model_tool_payload(
        artifacts=artifacts,
        message=message,
    )
    if len(serialized) <= _MAX_MODEL_TOOL_MESSAGE_CHARS:
        return serialized

    low = 0
    high = message_limit
    bounded = _serialize_model_tool_payload(
        artifacts=artifacts,
        message="...",
    )
    while low <= high:
        midpoint = (low + high) // 2
        message = result.message[:midpoint]
        if midpoint < len(result.message):
            message += "..."
        candidate = _serialize_model_tool_payload(
            artifacts=artifacts,
            message=message,
        )
        if len(candidate) <= _MAX_MODEL_TOOL_MESSAGE_CHARS:
            bounded = candidate
            low = midpoint + 1
        else:
            high = midpoint - 1
    return bounded


class ToolExecutionError(RuntimeError):
    def __init__(
        self,
        code: str,
        message: str,
        *,
        recoverable: bool,
        details: dict[str, Any] | None = None,
    ) -> None:
        self.code = code
        self.recoverable = recoverable
        self.details = (
            json.loads(json.dumps(details, allow_nan=False))
            if details is not None
            else None
        )
        super().__init__(message)


class ArtifactStore(Protocol):
    def require(self, reference: ArtifactRef | str) -> Any: ...

    def list_artifacts(self, *, kind: str | None = None) -> list[Any]: ...

    def save_artifact(
        self,
        *,
        kind: str,
        content: dict[str, Any],
        mime: str = "application/json",
        status: str = "active",
        version: int = 1,
        provenance: dict[str, Any] | None = None,
        summary: str | None = None,
    ) -> ArtifactRef: ...

    def save_dataset_plan(
        self,
        plan: Any,
        *,
        status: str = "draft",
        prior_id: str | None = None,
        prior_version: int | None = None,
        provenance: dict[str, Any] | None = None,
    ) -> ArtifactRef: ...

    def save_dataset(
        self,
        artifact: dict[str, Any],
        *,
        make_active: bool = False,
    ) -> ArtifactRef: ...

    def restore_nhanes_sql(
        self, envelope: dict[str, Any], *, plan: Any, thread_id: str, sql: str,
    ) -> Any: ...

    def save_replacement_dataset(
        self,
        artifact: dict[str, Any],
        *,
        predecessor_ref: ArtifactRef,
        plan_ref: ArtifactRef,
        feedback_ref: ArtifactRef,
        provenance: dict[str, Any] | None = None,
    ) -> ArtifactRef: ...

    def get_dataset_persistence_attempt(
        self,
        dataset_id: str,
    ) -> dict[str, Any] | None: ...

    def begin_dataset_persistence_attempt(
        self,
        attempt: dict[str, Any],
    ) -> dict[str, Any]: ...

    def advance_dataset_persistence_attempt(
        self,
        dataset_id: str,
        *,
        lineage: dict[str, Any],
        expected_state: str,
        state: str,
        manifest: dict[str, Any] | None = None,
        dataset: dict[str, Any] | None = None,
    ) -> dict[str, Any]: ...

    def commit_dataset_persistence_attempt(
        self,
        dataset_id: str,
        *,
        lineage: dict[str, Any],
        artifact: dict[str, Any],
        plan_ref: ArtifactRef,
        predecessor_ref: ArtifactRef | None = None,
        feedback_ref: ArtifactRef | None = None,
        provenance: dict[str, Any] | None = None,
    ) -> ArtifactRef: ...

    def dataset_for_review(self, dataset_id: str, version: int, *, kind: str | None = None) -> tuple[Any, str | None]: ...

    def require_nhanes_reference(self, ref: ArtifactRef) -> Any: ...

    def nhanes_pending_ancestors(self, lineage: dict[str, Any]) -> tuple[ArtifactRef, ...]: ...

    def activate_dataset(
        self,
        reference: ArtifactRef,
        *,
        expected_status: str = "pending_review",
        provenance: dict[str, Any] | None = None,
    ) -> ArtifactRef: ...

    def transition_artifact_status(
        self,
        reference: ArtifactRef,
        *,
        expected_status: str,
        status: str,
        provenance: dict[str, Any] | None = None,
    ) -> ArtifactRef: ...

    def transition_artifact_statuses(
        self,
        references: tuple[ArtifactRef, ...],
        *,
        expected_status: str,
        status: str,
        provenance: dict[str, Any] | None = None,
    ) -> tuple[ArtifactRef, ...]: ...

    def snapshot(self) -> dict[str, Any]: ...


@dataclass(frozen=True)
class ToolContext:
    studies: StudyRegistry
    artifact_store: ArtifactStore
    thread_id: str
    policy: Any
    thread_storage: ThreadStorageScope | None = None
    attachment_store: Any | None = None
    authorized_attachment_ids: tuple[str, ...] = ()
    current_attachment_ids: tuple[str, ...] = ()
    analysis_review_feedback_history: tuple[dict[str, Any], ...] = ()


def require_context_study(context: ToolContext, study_id: str) -> StudyBundle:
    normalized = str(study_id or "").strip()
    if not context.studies.values:
        raise ToolExecutionError(
            "NO_STUDY_PACKAGE_INSTALLED",
            "No study package is installed.",
            recoverable=True,
        )
    study = context.studies.get(normalized)
    if study is None:
        raise ToolExecutionError(
            "STUDY_NOT_AVAILABLE",
            f"The requested study package is unavailable: {normalized}",
            recoverable=True,
            details={
                "requested_study_id": normalized,
                "available_study_ids": list(context.studies.ids),
            },
        )
    return study


class AgentTool(Protocol):
    spec: ToolSpec

    def invoke(
        self,
        arguments: dict[str, Any],
        context: ToolContext,
    ) -> ToolResult: ...
