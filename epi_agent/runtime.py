"""Reusable bounded model/tool runtime for Epi-Agent capabilities."""
from __future__ import annotations

import json
import logging
import time
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from functools import partial
from typing import Any, Callable, NotRequired

from langchain_core.messages import (
    AIMessage,
    HumanMessage,
    SystemMessage,
    ToolMessage,
)
from langchain_core.runnables import RunnableLambda
from langgraph.errors import GraphInterrupt
from langgraph.graph import END, START, StateGraph
from langgraph.graph.state import CompiledStateGraph
from langgraph.types import RunnableConfig, interrupt

from epi_agent.activity import ActivitySink, NULL_ACTIVITY_SINK, notify_activity
from epi_agent.artifacts import StateArtifactStore, is_plan_review_revision_reference
from epi_agent.metadata_evidence import uses_assessed_clarification
from epi_agent.model_responses import (
    ModelResponseProtocolError,
    observe_model_response,
)
from epi_agent.plan_revisions import _clarification_revision_requests, dataset_feedback_for_turn
from epi_agent.protocol import (
    ArtifactRef,
    ToolContext,
    ToolExecutionError,
    ToolResult,
    serialize_tool_result,
)
from epi_agent.registry import ToolRegistry
from epi_agent.tool_tracking import ToolTracking, record_unexecuted
from epi_agent.studies import StudyRegistry
from epi_agent.tool_call_protocol import (
    TOOL_ARGUMENT_REPAIR_REQUIRED_CODE,
    aborted_tool_messages,
    error_tool_message,
    internal_tool_error,
    sanitize_tool_error_history,
    tool_error_content as _tool_error_content,
)
from graph.conversation_schema import ReviewDecisionFields
from graph.conversation_events import (
    append_conversation_event,
    build_assistant_event,
    build_attachment_event,
    build_clarification_exchange_event,
    build_review_decision_event,
)
from graph.state import LangChainAgentState
from graph.state import MetaKeys
from utils.model_runtime_profiles import (
    ModelRuntimeProfile,
    PROVIDER_OPENAI_COMPATIBLE,
    PROVIDER_OPENROUTER,
)
from utils.run_cancellation import RunCancelled, cancellation_point
from utils.runtime_defaults import DEFAULT_EPI_AGENT_MAX_ITERATIONS


_REPEATED_FAILURE_LIMIT = 2
_REPEATED_TOOL_CALL_REJECTED_CODE = "REPEATED_TOOL_CALL_REJECTED"
_TOOL_ARGUMENT_REPAIR_EXHAUSTED_CODE = "TOOL_ARGUMENT_REPAIR_EXHAUSTED"
_SQL_REPAIR_ERROR_CODE = "SQL_REPAIR_REQUIRED"
_SQL_REPAIR_EXHAUSTED_CODE = "SQL_REPAIR_BUDGET_EXHAUSTED"
_SQL_REPAIR_TOOL_NAME = "dbrag-validate_and_extract"
_SQL_REPAIR_CANDIDATE_LIMIT = 5
_PYTHON_TOOL_NAME = "analysis-run_custom_python"
_PYTHON_POLICY_BLOCKED_CODE = "POLICY_BLOCKED"
_PYTHON_POLICY_EXHAUSTED_CODE = "POLICY_REPAIR_EXHAUSTED"
_PYTHON_POLICY_REPAIR_LIMIT = 1
_PYTHON_DEPENDENCY_MISSING_CODE = "DEPENDENCY_NOT_AVAILABLE"
_PYTHON_DEPENDENCY_EXHAUSTED_CODE = "DEPENDENCY_REPAIR_EXHAUSTED"
_PYTHON_DEPENDENCY_REPAIR_LIMIT = 1
_LOGGER = logging.getLogger(__name__)
_DATASET_ARTIFACT_KINDS = {
    "analysis_dataset",
    "dataset",
    "db_rag_result",
    "subset",
}
_COMMENTARY_ARTIFACT_KINDS = _DATASET_ARTIFACT_KINDS | {"analysis_run", "figure", "table"}
_TOOL_FAILURE_RECOVERY_INSTRUCTION = (
    "Correct the call, choose another tool, or answer from existing evidence. "
    "Do not repeat the failed call unchanged."
)
_TOOL_FAILURE_FINAL_INSTRUCTION = (
    "The unchanged failed call was rejected and was not executed again. "
    "Do not call any tool. Provide the best supported answer from existing "
    "evidence, clearly state what could not be completed, and do not invent "
    "unavailable results."
)


class GenericEpiAgentState(LangChainAgentState):
    artifact_ids: list[str]
    artifacts: dict[str, Any]
    final_response: str | None
    iteration_count: int
    failure_signatures: list[str]
    tool_argument_repair_attempted: NotRequired[bool]
    current_turn_artifact_refs: list[dict[str, Any]]
    current_turn_output_artifact_refs: list[dict[str, Any]]
    analysis_review_feedback_history: list[dict[str, Any]]
    meta: NotRequired[dict[str, Any]]
    output: NotRequired[dict[str, Any]]
    terminal_error: NotRequired[dict[str, Any]]
    terminal_control: NotRequired[dict[str, Any]]
    completion_blocked: NotRequired[bool]
    model_output_state: NotRequired[dict[str, Any]]
    cancelled_turn: NotRequired[dict[str, Any]]


ToolContextFactory = Callable[
    [dict[str, Any], RunnableConfig, StateArtifactStore], ToolContext
]
CompletionIssues = Callable[[dict[str, Any]], list[str]]
ContextPromptFactory = Callable[[dict[str, Any]], str]
ToolSuccessStateReducer = Callable[
    [dict[str, Any], str, dict[str, Any], ToolResult],
    dict[str, Any],
]


class ContextPromptError(RuntimeError):
    """Dynamic model context cannot be constructed safely."""


def _no_tool_success_state_patch(
    _state: dict[str, Any],
    _name: str,
    _arguments: dict[str, Any],
    _result: ToolResult,
) -> dict[str, Any]:
    return {}


@dataclass(frozen=True)
class EpiAgentRuntimeConfig:
    agent_name: str
    system_prompt: str
    registry: ToolRegistry
    studies: StudyRegistry
    context_factory: ToolContextFactory
    model_profile: ModelRuntimeProfile
    activity_sink: ActivitySink = NULL_ACTIVITY_SINK
    completion_issues: CompletionIssues = lambda _state: []
    context_prompt_factory: ContextPromptFactory = lambda _state: ""
    tool_success_state_reducer: ToolSuccessStateReducer = (
        _no_tool_success_state_patch
    )
    max_iterations: int = DEFAULT_EPI_AGENT_MAX_ITERATIONS


def _terminal_error(code: str, message: str) -> dict[str, Any]:
    return {"code": code, "message": message, "recoverable": False}


def _terminal_model_patch(error: dict[str, Any]) -> dict[str, Any]:
    return {
        "messages": [AIMessage(content="")],
        "terminal_error": error,
        "completion_blocked": False,
    }


def _failure_signature(
    code: str,
    name: str,
    arguments: dict[str, Any],
    *,
    repair_fields: list[str] | None = None,
) -> str:
    record: dict[str, Any] = {"arguments": arguments, "code": code, "tool": name}
    if (
        isinstance(repair_fields, list)
        and repair_fields
        and all(isinstance(field, str) for field in repair_fields)
    ):
        record["repair_fields"] = sorted(set(repair_fields))
    return json.dumps(
        record,
        default=str,
        sort_keys=True,
    )


def _failure_record(signature: str) -> dict[str, Any]:
    try:
        value = json.loads(signature)
    except (TypeError, ValueError):
        return {}
    return value if isinstance(value, dict) else {}


def _sql_repair_attempts(signatures: list[str]) -> int:
    return len(_sql_repair_failure_signatures(signatures))


def _sql_repair_failure_signatures(signatures: list[str]) -> list[str]:
    matching: list[str] = []
    for signature in signatures:
        record = _failure_record(signature)
        if (
            record.get("code") == _SQL_REPAIR_ERROR_CODE
            and record.get("tool") == _SQL_REPAIR_TOOL_NAME
        ):
            matching.append(signature)
    return matching


def _sql_repair_budget_exhausted(signatures: list[str]) -> bool:
    return _sql_repair_attempts(signatures) >= _SQL_REPAIR_CANDIDATE_LIMIT


def _python_policy_failure_signatures(signatures: list[str]) -> list[str]:
    matching: list[str] = []
    for signature in signatures:
        record = _failure_record(signature)
        if (
            record.get("tool") == _PYTHON_TOOL_NAME
            and record.get("code")
            in {_PYTHON_POLICY_BLOCKED_CODE, _PYTHON_POLICY_EXHAUSTED_CODE}
        ):
            matching.append(signature)
    return matching


def _python_policy_repair_attempts(signatures: list[str]) -> int:
    return sum(
        _failure_record(signature).get("code") == _PYTHON_POLICY_BLOCKED_CODE
        for signature in _python_policy_failure_signatures(signatures)
    )


def _python_policy_repair_exhausted(signatures: list[str]) -> bool:
    return any(
        _failure_record(signature).get("code") == _PYTHON_POLICY_EXHAUSTED_CODE
        for signature in _python_policy_failure_signatures(signatures)
    )


def _python_dependency_failure_signatures(
    signatures: list[str],
) -> list[str]:
    matching: list[str] = []
    for signature in signatures:
        record = _failure_record(signature)
        if (
            record.get("tool") == _PYTHON_TOOL_NAME
            and record.get("code")
            in {
                _PYTHON_DEPENDENCY_MISSING_CODE,
                _PYTHON_DEPENDENCY_EXHAUSTED_CODE,
            }
        ):
            matching.append(signature)
    return matching


def _python_dependency_repair_attempts(signatures: list[str]) -> int:
    return sum(
        _failure_record(signature).get("code")
        == _PYTHON_DEPENDENCY_MISSING_CODE
        for signature in _python_dependency_failure_signatures(signatures)
    )


def _python_dependency_repair_exhausted(signatures: list[str]) -> bool:
    return any(
        _failure_record(signature).get("code")
        == _PYTHON_DEPENDENCY_EXHAUSTED_CODE
        for signature in _python_dependency_failure_signatures(signatures)
    )


def _python_unavailable(signatures: list[str]) -> bool:
    return _python_policy_repair_exhausted(
        signatures
    ) or _python_dependency_repair_exhausted(signatures)


def _python_turn_failure_signatures(signatures: list[str]) -> list[str]:
    matching = set(_python_policy_failure_signatures(signatures))
    matching.update(_python_dependency_failure_signatures(signatures))
    return [signature for signature in signatures if signature in matching]


def _persistent_failure_signatures(signatures: list[str]) -> list[str]:
    sql_signatures = set(_sql_repair_failure_signatures(signatures))
    python_signatures = set(_python_turn_failure_signatures(signatures))
    return [
        signature
        for signature in signatures
        if signature in sql_signatures or signature in python_signatures
    ]


def _python_policy_exhausted_error(
    *,
    details: dict[str, Any] | None = None,
    executed: bool,
) -> ToolExecutionError:
    selected_details = dict(details or {})
    selected_details.update(
        {
            "executed": executed,
            "instruction": (
                "Do not call custom Python again in this user run. Use another "
                "permitted evidence tool or answer from existing evidence "
                "without inventing results."
            ),
            "python_available": False,
            "repair_attempts_remaining": 0,
        }
    )
    return ToolExecutionError(
        _PYTHON_POLICY_EXHAUSTED_CODE,
        "Custom Python policy correction is exhausted for this user run.",
        recoverable=True,
        details=selected_details,
    )


def _python_dependency_exhausted_error(
    *,
    details: dict[str, Any] | None = None,
    executed: bool,
) -> ToolExecutionError:
    selected_details = dict(details or {})
    missing_module = str(
        selected_details.get("missing_module") or "the requested package"
    )
    selected_details.update(
        {
            "executed": executed,
            "instruction": (
                "Do not call custom Python again in this user run. Warn that "
                f"{missing_module} is required and no valid installed "
                "alternative was found. Tell the user to add the correct "
                "pinned dependency to requirements.txt, restart Epi-AI-Agent, "
                "and retry. State that no result was produced; do not invent "
                "one."
            ),
            "python_available": False,
            "repair_attempts_remaining": 0,
        }
    )
    return ToolExecutionError(
        _PYTHON_DEPENDENCY_EXHAUSTED_CODE,
        "No valid installed alternative resolved the missing Python dependency.",
        recoverable=True,
        details=selected_details,
    )


def _failure_repair_key(signature: str) -> str:
    record = _failure_record(signature)
    fields = record.get("repair_fields")
    arguments = record.get("arguments")
    if not (
        isinstance(fields, list)
        and fields
        and all(isinstance(field, str) for field in fields)
        and isinstance(arguments, dict)
    ):
        return signature
    # Retain the full arguments in history; compare only the declared repair
    # fields so unrelated edits cannot disguise the same unresolved failure.
    record["arguments"] = {field: arguments.get(field) for field in fields}
    return json.dumps(record, default=str, sort_keys=True)


def _repeated_failure(signatures: list[str]) -> bool:
    if signatures:
        latest = _failure_record(signatures[-1])
        if latest.get("code") == "INVALID_ARGUMENTS" or (
            latest.get("code") == _SQL_REPAIR_ERROR_CODE
            and latest.get("tool") == _SQL_REPAIR_TOOL_NAME
        ) or (
            latest.get("tool") == _PYTHON_TOOL_NAME
            and latest.get("code")
            in {
                _PYTHON_POLICY_BLOCKED_CODE,
                _PYTHON_POLICY_EXHAUSTED_CODE,
                _PYTHON_DEPENDENCY_MISSING_CODE,
                _PYTHON_DEPENDENCY_EXHAUSTED_CODE,
            }
        ):
            return False
    return len(signatures) >= _REPEATED_FAILURE_LIMIT and all(
        _failure_repair_key(item) == _failure_repair_key(signatures[-1])
        for item in signatures[-_REPEATED_FAILURE_LIMIT:]
    )


def _tool_failure_recovery_required(signatures: list[str]) -> bool:
    return any(
        _failure_record(signature).get("code")
        == _REPEATED_TOOL_CALL_REJECTED_CODE
        for signature in signatures
    ) or _repeated_failure(signatures)


def _canonical_tool_arguments(arguments: dict[str, Any]) -> str:
    return json.dumps(
        arguments,
        default=str,
        ensure_ascii=False,
        separators=(",", ":"),
        sort_keys=True,
    )


def _matching_failed_call(
    signatures: list[str],
    name: str,
    arguments: dict[str, Any],
) -> dict[str, Any] | None:
    candidate = _canonical_tool_arguments(arguments)
    for signature in reversed(signatures):
        record = _failure_record(signature)
        recorded_arguments = record.get("arguments")
        if record.get("tool") != name or not isinstance(
            recorded_arguments,
            dict,
        ):
            continue
        if (
            name == _PYTHON_TOOL_NAME
            and record.get("code")
            in {
                _PYTHON_POLICY_BLOCKED_CODE,
                _PYTHON_POLICY_EXHAUSTED_CODE,
                _PYTHON_DEPENDENCY_MISSING_CODE,
                _PYTHON_DEPENDENCY_EXHAUSTED_CODE,
            }
            and isinstance(arguments.get("code"), str)
            and recorded_arguments.get("code") == arguments["code"]
        ):
            return record
        if _canonical_tool_arguments(recorded_arguments) == candidate:
            return record
    return None


def _with_recovery_instruction(error: ToolExecutionError) -> ToolExecutionError:
    if not error.recoverable:
        return error
    details = dict(error.details or {})
    details.setdefault("instruction", _TOOL_FAILURE_RECOVERY_INSTRUCTION)
    return ToolExecutionError(
        error.code,
        str(error),
        recoverable=True,
        details=details,
    )


def _response_id(message: AIMessage) -> str:
    return str(
        dict(message.response_metadata or {}).get("id")
        or message.id
        or ""
    ).strip()


def _consolidate_response_chain(
    state: dict[str, Any],
    latest: AIMessage,
    response_ids: list[str],
) -> AIMessage:
    if not response_ids:
        return latest
    selected = set(response_ids)
    segments = [
        message
        for message in list(state.get("messages") or [])
        if isinstance(message, AIMessage)
        and _response_id(message) in selected
    ]
    segments.append(latest)
    text = "".join(str(message.text) for message in segments)
    tool_calls: dict[str, dict[str, Any]] = {}
    for message in segments:
        for call in list(message.tool_calls or []):
            tool_calls.setdefault(str(call["id"]), dict(call))
    return AIMessage(
        content=text,
        id=latest.id,
        response_metadata=dict(latest.response_metadata or {}),
        usage_metadata=latest.usage_metadata,
        additional_kwargs=dict(latest.additional_kwargs or {}),
        tool_calls=list(tool_calls.values()),
    )


def _invalid_tool_call_feedback(answer: AIMessage) -> SystemMessage:
    invalid_calls = []
    for call in list(answer.invalid_tool_calls or []):
        arguments = call.get("args")
        if not isinstance(arguments, str):
            arguments = json.dumps(arguments, default=str, sort_keys=True)
        invalid_calls.append(
            {
                "arguments": arguments[:2_000],
                "error": str(
                    call.get("error") or "Malformed tool arguments"
                )[:1_000],
                "name": str(call.get("name") or "")[:200],
            }
        )
    return SystemMessage(
        content=json.dumps(
            {
                "code": TOOL_ARGUMENT_REPAIR_REQUIRED_CODE,
                "instruction": (
                    "Call the intended tool once more with valid JSON arguments "
                    "matching its advertised schema. This is the only repair "
                    "attempt. Do not repeat the rejected arguments."
                ),
                "invalid_calls": invalid_calls,
            },
            separators=(",", ":"),
            sort_keys=True,
        )
    )


def _record_model_observation(
    model_output_state: dict[str, Any],
    answer: AIMessage,
    *,
    duration_ms: int,
    provider: str,
    served_model_id: str,
) -> tuple[dict[str, Any], Any]:
    observation = observe_model_response(answer)
    current = dict(model_output_state)
    record = {
        **observation.as_checkpoint_record(),
        "created_at": datetime.now(timezone.utc).isoformat(),
        "duration_ms": duration_ms,
    }
    telemetry = [
        dict(item)
        for item in list(current.get("telemetry") or [])[-99:]
        if isinstance(item, dict)
    ]
    telemetry.append(record)
    current["telemetry"] = telemetry
    current["provider"] = provider
    current["served_model_id"] = served_model_id

    tokens_complete = bool(current.get("token_usage_complete", True)) and (
        observation.input_tokens is not None
        and observation.output_tokens is not None
    )
    current["token_usage_complete"] = tokens_complete
    if tokens_complete:
        current["aggregate_input_tokens"] = int(
            current.get("aggregate_input_tokens") or 0
        ) + observation.input_tokens
        current["aggregate_output_tokens"] = int(
            current.get("aggregate_output_tokens") or 0
        ) + observation.output_tokens
    else:
        current["aggregate_input_tokens"] = None
        current["aggregate_output_tokens"] = None

    reasoning_complete = bool(current.get("reasoning_usage_complete", True)) and (
        observation.reasoning_tokens is not None
    )
    current["reasoning_usage_complete"] = reasoning_complete
    current["aggregate_reasoning_tokens"] = (
        int(current.get("aggregate_reasoning_tokens") or 0)
        + observation.reasoning_tokens
        if reasoning_complete
        else None
    )

    actual_cost_complete = (
        provider == "openrouter"
        and bool(current.get("actual_cost_complete", True))
        and observation.actual_cost_usd is not None
    )
    current["actual_cost_complete"] = actual_cost_complete
    current["aggregate_actual_openrouter_cost_usd"] = (
        float(current.get("aggregate_actual_openrouter_cost_usd") or 0)
        + observation.actual_cost_usd
        if actual_cost_complete
        else None
    )
    _LOGGER.info(
        "model_response_segment",
        extra={"model_response": record},
    )
    return current, observation


def _model_output_error_patch(
    state: dict[str, Any],
    *,
    code: str,
    message: str,
) -> dict[str, Any]:
    output_state = dict(state)
    output_state["phase"] = "exhausted"
    output_state["terminal_outcome"] = code
    return {
        **_terminal_model_patch(_terminal_error(code, message)),
        "model_output_state": output_state,
    }


def _insert_fresh_context(
    messages: list[Any],
    context: HumanMessage,
) -> list[Any]:
    latest_response_index = -1
    for index in range(len(messages) - 1, -1, -1):
        message = messages[index]
        if not isinstance(message, AIMessage):
            continue
        response_id = str(message.response_metadata.get("id") or "")
        if response_id.startswith("resp_"):
            latest_response_index = index
            break

    for index in range(len(messages) - 1, -1, -1):
        if isinstance(messages[index], HumanMessage):
            if index > latest_response_index:
                return [*messages[:index], context, *messages[index:]]
            break

    # Responses API compaction sends only messages after the latest resp_* AI
    # message. During a tool loop, append refreshed context after tool outputs
    # so it remains in that transmitted suffix.
    return [*messages, context]


def _adapt_messages_for_profile(
    messages: list[Any],
    profile: Any,
) -> list[Any]:
    """Providers without mid-conversation system support (Anthropic) reject
    non-consecutive system messages; re-emit them as user turns at request
    time so checkpointed state stays provider-agnostic."""
    if getattr(profile, "supports_mid_conversation_system", True):
        return messages
    # Strictest common contract (Anthropic SDK, many vLLM chat templates):
    # exactly one system message, at index 0. Later system turns are re-sent
    # as user turns; adjacent user turns merge downstream where needed.
    return [
        messages[0],
        *[
            HumanMessage(content=message.content)
            if isinstance(message, SystemMessage)
            else message
            for message in messages[1:]
        ],
    ]


def _prepare_model_request(
    state: dict[str, Any],
    *,
    agent_config: EpiAgentRuntimeConfig,
) -> (
    dict[str, Any]
    | tuple[int, dict[str, Any], str, list[Any], int]
):
    failures = list(state.get("failure_signatures") or [])
    tool_failure_recovery = _tool_failure_recovery_required(failures)

    iteration_count = int(state.get("iteration_count") or 0)
    dependency_warning = _python_dependency_terminal_warning(state)
    if (
        iteration_count >= agent_config.max_iterations
        and dependency_warning is not None
        and not tool_failure_recovery
    ):
        return {
            "messages": [AIMessage(content=dependency_warning)],
            "completion_blocked": False,
            "final_response": dependency_warning,
        }
    if (
        iteration_count >= agent_config.max_iterations
        and not tool_failure_recovery
    ):
        return _terminal_model_patch(
            _terminal_error(
                "MAX_ITERATIONS",
                f"The {agent_config.agent_name} agent reached its {agent_config.max_iterations}-iteration limit.",
            )
        )

    output_state = dict(state.get("model_output_state") or {})
    phase = str(output_state.get("phase") or "idle")
    events = (state.get("artifacts") or {}).get("conversation_events") or []
    state_messages = sanitize_tool_error_history(
        state.get("messages") or [],
        published_assistant_texts={
            event["text"].strip()
            for event in events
            if isinstance(event, dict)
            and event.get("type") == "assistant"
            and event.get("status") in ("commentary", "done")
            and isinstance(event.get("text"), str)
        },
    )
    try:
        context_prompt = agent_config.context_prompt_factory(state).strip()
    except ContextPromptError as error:
        return _terminal_model_patch(
            _terminal_error(
                "CONTEXT_CONFIGURATION_ERROR",
                str(error),
            )
        )
    if context_prompt:
        state_messages = _insert_fresh_context(
            state_messages,
            HumanMessage(content=context_prompt),
        )
    continuation_messages: list[SystemMessage] = []
    if phase in {"automatic", "authorized"}:
        continuation_messages.append(
            SystemMessage(
                content="Continue the same response from where it stopped."
            )
        )
    if tool_failure_recovery:
        continuation_messages.append(
            SystemMessage(
                content=json.dumps(
                    {
                        "code": "TOOL_FAILURE_RECOVERY",
                        "instruction": _TOOL_FAILURE_FINAL_INSTRUCTION,
                    },
                    separators=(",", ":"),
                    sort_keys=True,
                )
            )
        )
    elif _sql_repair_budget_exhausted(failures):
        continuation_messages.append(
            SystemMessage(
                content=json.dumps(
                    {
                        "code": _SQL_REPAIR_EXHAUSTED_CODE,
                        "instruction": (
                            "The initial SQL candidate and repairs 1 through 4 "
                            "were rejected. Do not call any tool. Explain the "
                            "final SQL diagnostic to the user, including that "
                            "no rejected SQL was executed."
                        ),
                    },
                    separators=(",", ":"),
                    sort_keys=True,
                )
            )
        )
    if (
        _python_policy_repair_exhausted(failures)
        and not tool_failure_recovery
        and not _sql_repair_budget_exhausted(failures)
    ):
        continuation_messages.append(
            SystemMessage(
                content=json.dumps(
                    {
                        "code": _PYTHON_POLICY_EXHAUSTED_CODE,
                        "instruction": (
                            "Custom Python is unavailable for the remainder of "
                            "this user run. Use another permitted evidence tool "
                            "or answer from existing evidence; do not invent "
                            "unavailable results."
                        ),
                    },
                    separators=(",", ":"),
                    sort_keys=True,
                )
            )
        )
    if (
        _python_dependency_repair_exhausted(failures)
        and not tool_failure_recovery
        and not _sql_repair_budget_exhausted(failures)
    ):
        continuation_messages.append(
            SystemMessage(
                content=json.dumps(
                    {
                        "code": _PYTHON_DEPENDENCY_EXHAUSTED_CODE,
                        "instruction": (
                            "Custom Python is unavailable for the remainder "
                            "of this user run. Give a concise package warning "
                            "with the reason and install/restart/retry steps. "
                            "State that no result was produced and do not "
                            "invent one. Other permitted tools remain available."
                        ),
                    },
                    separators=(",", ":"),
                    sort_keys=True,
                )
            )
        )
    budget = (
        agent_config.model_profile.user_output_token_increment
        if phase == "authorized"
        else agent_config.model_profile.initial_output_tokens
    )
    if phase in {"automatic", "authorized"}:
        remaining_output_tokens = (
            agent_config.model_profile.absolute_output_token_ceiling
            - int(output_state.get("chain_output_tokens") or 0)
        )
        if remaining_output_tokens <= 0:
            return _model_output_error_patch(
                output_state,
                code="MODEL_OUTPUT_LIMIT_EXHAUSTED",
                message=(
                    f"{agent_config.model_profile.label} exhausted its "
                    "technical output limit."
                ),
            )
        budget = min(budget, remaining_output_tokens)
    messages = _adapt_messages_for_profile(
        [
            SystemMessage(content=agent_config.system_prompt),
            *state_messages,
            *continuation_messages,
        ],
        agent_config.model_profile,
    )
    return iteration_count, output_state, phase, messages, budget


def _activity_thread_id(config: RunnableConfig) -> str:
    configurable = dict(config.get("configurable") or {})
    return str(
        configurable.get("conversation_thread_id")
        or configurable.get("thread_id")
        or ""
    )


def _model_tool_schemas(
    agent_config: EpiAgentRuntimeConfig,
    state: dict[str, Any],
) -> list[dict[str, Any]]:
    schemas = agent_config.registry.model_schemas(
        inline_local_references=(
            agent_config.model_profile.provider
            in {PROVIDER_OPENAI_COMPATIBLE, PROVIDER_OPENROUTER, "bedrock"}
        ),
    )
    if not _python_unavailable(list(state.get("failure_signatures") or [])):
        return schemas
    return [
        schema
        for schema in schemas
        if dict(schema.get("function") or {}).get("name") != _PYTHON_TOOL_NAME
    ]


def _call_model(
    state: dict[str, Any],
    config: RunnableConfig,
    *,
    agent_config: EpiAgentRuntimeConfig,
    model: Any,
) -> dict[str, Any]:
    cancellation_point()
    prepared = _prepare_model_request(state, agent_config=agent_config)
    if isinstance(prepared, dict):
        return prepared
    iteration_count, output_state, phase, messages, budget = prepared
    started_at = time.perf_counter()
    cancellation_point()
    thread_id = _activity_thread_id(config)
    notify_activity(agent_config.activity_sink, "model_started", thread_id)
    try:
        recovery_required = _tool_failure_recovery_required(
            list(state.get("failure_signatures") or [])
        )
        callable_model = (
            model
            if recovery_required
            else model.bind_tools(_model_tool_schemas(agent_config, state))
        )
        answer = callable_model.invoke(
            messages,
            config=config,
            **agent_config.model_profile.output_budget_kwargs(budget),
        )
    finally:
        cancellation_point()
    duration_ms = max(
        0,
        int((time.perf_counter() - started_at) * 1_000),
    )
    patch = _model_answer_patch(
        state,
        agent_config=agent_config,
        answer=answer,
        duration_ms=duration_ms,
        iteration_count=iteration_count,
        output_state=output_state,
        phase=phase,
    )
    notify_activity(agent_config.activity_sink, "model_completed", thread_id)
    return patch


async def _acall_model(
    state: dict[str, Any],
    config: RunnableConfig,
    *,
    agent_config: EpiAgentRuntimeConfig,
    model: Any,
) -> dict[str, Any]:
    cancellation_point()
    prepared = _prepare_model_request(state, agent_config=agent_config)
    if isinstance(prepared, dict):
        return prepared
    iteration_count, output_state, phase, messages, budget = prepared
    started_at = time.perf_counter()
    cancellation_point()
    thread_id = _activity_thread_id(config)
    notify_activity(agent_config.activity_sink, "model_started", thread_id)
    try:
        recovery_required = _tool_failure_recovery_required(
            list(state.get("failure_signatures") or [])
        )
        callable_model = (
            model
            if recovery_required
            else model.bind_tools(_model_tool_schemas(agent_config, state))
        )
        answer = await callable_model.ainvoke(
            messages,
            config=config,
            **agent_config.model_profile.output_budget_kwargs(budget),
        )
    finally:
        cancellation_point()
    duration_ms = max(
        0,
        int((time.perf_counter() - started_at) * 1_000),
    )
    patch = _model_answer_patch(
        state,
        agent_config=agent_config,
        answer=answer,
        duration_ms=duration_ms,
        iteration_count=iteration_count,
        output_state=output_state,
        phase=phase,
    )
    notify_activity(agent_config.activity_sink, "model_completed", thread_id)
    return patch


def _recorded_time(value: object) -> datetime | None:
    if not isinstance(value, str):
        return None
    try:
        timestamp = datetime.fromisoformat(value)
    except ValueError:
        return None
    return timestamp if timestamp.utcoffset() is not None else None


def _current_user_turn_started_at(
    artifacts: dict[str, Any], user_turn_hash: str | None,
) -> datetime | None:
    if not user_turn_hash:
        return None
    for event in reversed(artifacts.get("conversation_events") or []):
        if not isinstance(event, dict):
            return None
        if event.get("type") != "user":
            continue
        if (
            event.get("actor_role") != "user"
            or event.get("user_turn_hash") != user_turn_hash
            or not isinstance(event.get("event_id"), str)
            or not event["event_id"].strip()
            or type(event.get("seq")) is not int
            or event["seq"] < 1
        ):
            return None
        return _recorded_time(event.get("created_at"))
    return None


def _has_unapproved_commentary_artifacts(
    state: dict[str, Any], artifacts: dict[str, Any], user_turn_hash: str | None,
) -> bool:
    current_refs = [
        *(state.get("current_turn_artifact_refs") or []),
        *(state.get("current_turn_output_artifact_refs") or []),
    ]
    if current_refs:
        store = StateArtifactStore.from_state(state)
        for value in current_refs:
            if not isinstance(value, dict) or not isinstance(value.get("kind"), str):
                return True
            if value["kind"] not in _COMMENTARY_ARTIFACT_KINDS:
                continue
            try:
                artifact = store.require(ArtifactRef(
                    id=str(value["id"]), kind=value["kind"], version=int(value["version"]),
                ))
            except (KeyError, TypeError, ValueError):
                return True
            if artifact.status != "active":
                return True

    # Failed tools can retain outputs without returning a ToolResult and
    # adding its references. Only ignore such outputs when they predate this turn.
    turn_started_at = _current_user_turn_started_at(artifacts, user_turn_hash)
    for collection, default_kind, default_status in (
        ("files", "", None),
        ("datasets", "dataset", "active"),
    ):
        for record in (artifacts.get(collection) or {}).values():
            if (
                not isinstance(record, dict)
                or record.get("kind", default_kind) not in _COMMENTARY_ARTIFACT_KINDS
                or record.get("status", default_status) == "active"
            ):
                continue
            created_at = _recorded_time(record.get("created_at"))
            if turn_started_at is None or created_at is None or created_at >= turn_started_at:
                return True
    return False


def _assistant_commentary_patch(
    state: dict[str, Any], answer: AIMessage, *, agent_name: str,
) -> dict[str, Any]:
    text = str(answer.text).strip()
    if not text:
        return {}
    artifacts = dict(state.get("artifacts") or {})
    if uses_assessed_clarification(answer.tool_calls, artifacts):
        return {}
    meta = dict(state.get("meta") or {})
    user_turn_hash = str(meta.get(MetaKeys.LAST_USER_MESSAGE_HASH) or "").strip() or None
    if _has_unapproved_commentary_artifacts(state, artifacts, user_turn_hash):
        return {}
    event_state = append_conversation_event(
        {"artifacts": artifacts, "meta": meta},
        build_assistant_event(
            actor=agent_name,
            user_turn_hash=user_turn_hash,
            text=text,
            status="commentary",
        ),
    )
    return {"artifacts": event_state["artifacts"], "meta": event_state["meta"]}


def _model_answer_patch(
    state: dict[str, Any],
    *,
    agent_config: EpiAgentRuntimeConfig,
    answer: Any,
    duration_ms: int,
    iteration_count: int,
    output_state: dict[str, Any],
    phase: str,
) -> dict[str, Any]:
    if not isinstance(answer, AIMessage):
        raise TypeError("The Epi-Agent model must return an AIMessage")

    tool_failure_recovery = _tool_failure_recovery_required(
        list(state.get("failure_signatures") or [])
    )

    try:
        output_state, observation = _record_model_observation(
            output_state,
            answer,
            duration_ms=duration_ms,
            provider=agent_config.model_profile.provider,
            served_model_id=agent_config.model_profile.served_model_id,
        )
    except ModelResponseProtocolError as exc:
        return _model_output_error_patch(
            output_state,
            code="MODEL_INCOMPLETE_RESPONSE",
            message=str(exc),
        )

    dependency_warning = (
        _python_dependency_terminal_warning(state)
        if not answer.tool_calls and not answer.invalid_tool_calls
        else None
    )

    if (
        observation.status == "incomplete"
        and observation.incomplete_reason == "max_output_tokens"
        and tool_failure_recovery
        and not str(answer.text).strip()
    ):
        return _model_output_error_patch(
            output_state,
            code="TOOL_FAILURE_RECOVERY_INCOMPLETE",
            message="The text-only tool-failure recovery returned no usable text.",
        )

    if (
        observation.status == "incomplete"
        and dependency_warning is None
        and not (
            tool_failure_recovery
            and observation.incomplete_reason == "max_output_tokens"
        )
    ):
        if observation.incomplete_reason != "max_output_tokens":
            return _model_output_error_patch(
                output_state,
                code="MODEL_INCOMPLETE_RESPONSE",
                message=(
                    "The model response was incomplete: "
                    f"{observation.incomplete_reason or 'unknown'}."
                ),
            )
        chain_response_ids = [
            str(value)
            for value in list(
                output_state.get("chain_response_ids") or []
            )
            if str(value)
        ]
        chain_response_ids.append(observation.response_id)
        output_state["chain_response_ids"] = chain_response_ids
        output_state["chain_output_tokens"] = int(
            output_state.get("chain_output_tokens") or 0
        ) + (observation.output_tokens or 0)
        if (
            output_state["chain_output_tokens"]
            >= agent_config.model_profile.absolute_output_token_ceiling
        ):
            return _model_output_error_patch(
                output_state,
                code="MODEL_OUTPUT_LIMIT_EXHAUSTED",
                message=(
                    f"{agent_config.model_profile.label} exhausted its "
                    "technical output limit."
                ),
            )
        if phase == "authorized":
            return _model_output_error_patch(
                output_state,
                code="MODEL_OUTPUT_LIMIT_EXHAUSTED",
                message=(
                    f"{agent_config.model_profile.label} exhausted its "
                    "explicitly authorized output limit."
                ),
            )
        if phase == "automatic":
            if not agent_config.model_profile.output_approval_required:
                output_state["phase"] = "automatic"
                output_state["continuation_count"] = int(
                    output_state.get("continuation_count") or 0
                ) + 1
                return {
                    "messages": [answer],
                    "iteration_count": iteration_count + 1,
                    "completion_blocked": True,
                    "final_response": None,
                    "model_output_state": output_state,
                }
            if output_state.get("user_increment_consumed"):
                return _model_output_error_patch(
                    output_state,
                    code="MODEL_OUTPUT_LIMIT_EXHAUSTED",
                    message="The continuation increment was already used.",
                )
            output_state["phase"] = "awaiting_user"
        else:
            output_state["phase"] = "automatic"
            output_state["continuation_count"] = int(
                output_state.get("continuation_count") or 0
            ) + 1
        return {
            "messages": [answer],
            "iteration_count": iteration_count + 1,
            "completion_blocked": True,
            "final_response": None,
            "model_output_state": output_state,
        }

    if tool_failure_recovery and (
        answer.tool_calls or answer.invalid_tool_calls
    ):
        return {
            **_terminal_model_patch(
                _terminal_error(
                    "TOOL_FAILURE_RECOVERY_FAILED",
                    (
                        "The model requested a tool during its text-only "
                        "recovery response."
                    ),
                )
            ),
            "model_output_state": output_state,
        }

    if answer.invalid_tool_calls:
        if state.get("tool_argument_repair_attempted"):
            return {
                **_terminal_model_patch(
                    _terminal_error(
                        _TOOL_ARGUMENT_REPAIR_EXHAUSTED_CODE,
                        (
                            "The model produced malformed tool arguments "
                            "after its one repair attempt."
                        ),
                    )
                ),
                "model_output_state": output_state,
                "tool_argument_repair_attempted": True,
            }
        return {
            "messages": [_invalid_tool_call_feedback(answer)],
            "iteration_count": iteration_count + 1,
            "completion_blocked": True,
            "final_response": None,
            "model_output_state": output_state,
            "tool_argument_repair_attempted": True,
        }

    answer = _consolidate_response_chain(
        state,
        answer,
        [
            str(value)
            for value in list(
                output_state.get("chain_response_ids") or []
            )
            if str(value)
        ],
    )
    if not answer.tool_calls and dependency_warning is not None:
        answer = answer.model_copy(update={"content": dependency_warning})
    output_state.update(
        {
            "phase": "idle",
            "chain_response_ids": [],
            "chain_output_tokens": 0,
            "terminal_outcome": "complete",
        }
    )

    patch: dict[str, Any] = {
        "messages": [answer],
        "iteration_count": iteration_count + 1,
        "completion_blocked": False,
        "model_output_state": output_state,
    }
    if answer.tool_calls:
        patch.update(_assistant_commentary_patch(state, answer, agent_name=agent_config.agent_name))
    if not answer.tool_calls:
        issues = (
            []
            if tool_failure_recovery
            else agent_config.completion_issues(
                {
                    **state,
                    "candidate_final_response": str(answer.text),
                }
            )
        )
        if issues:
            patch.update(_assistant_commentary_patch(state, answer, agent_name=agent_config.agent_name))
            patch.update(
                {
                    "messages": [
                        answer,
                        SystemMessage(
                            content=json.dumps(
                                {
                                    "code": "WORK_INCOMPLETE",
                                    "instruction": "Continue using available tools until the required work is complete.",
                                    "issues": issues,
                                },
                                separators=(",", ":"),
                                sort_keys=True,
                            )
                        ),
                    ],
                    "completion_blocked": True,
                    "final_response": None,
                }
            )
        else:
            final_response = str(answer.text)
            user_turn_hash = str(
                dict(state.get("meta") or {}).get(
                    MetaKeys.LAST_USER_MESSAGE_HASH
                )
                or ""
            ).strip() or None
            event_state = append_conversation_event(
                {
                    "artifacts": dict(state.get("artifacts") or {}),
                    "meta": dict(state.get("meta") or {}),
                },
                build_assistant_event(
                    actor=agent_config.agent_name,
                    user_turn_hash=user_turn_hash,
                    text=final_response,
                    status="done",
                ),
            )
            assistant_event_id = str(
                event_state["artifacts"]["conversation_events"][-1][
                    "event_id"
                ]
            )
            artifact_store = StateArtifactStore.from_state(event_state)
            attached_dataset_ids: set[str] = set()
            for value in list(
                state.get("current_turn_artifact_refs") or []
            ):
                if (
                    not isinstance(value, dict)
                    or value.get("kind") not in _DATASET_ARTIFACT_KINDS
                ):
                    continue
                try:
                    reference = ArtifactRef(
                        id=str(value["id"]),
                        kind=str(value["kind"]),
                        version=int(value["version"]),
                    )
                    stored = artifact_store.require(reference)
                except (KeyError, TypeError, ValueError):
                    continue
                if (
                    stored.status != "active"
                    or reference.id in attached_dataset_ids
                ):
                    continue
                event_state = append_conversation_event(
                    event_state,
                    build_attachment_event(
                        actor=agent_config.agent_name,
                        user_turn_hash=user_turn_hash,
                        artifact_id=reference.id,
                        relationship="output",
                        parent_event_id=assistant_event_id,
                        status="available",
                    ),
                )
                attached_dataset_ids.add(reference.id)
            attached_output_ids: set[str] = set()
            for value in list(
                state.get("current_turn_output_artifact_refs") or []
            ):
                if not isinstance(value, dict):
                    continue
                try:
                    reference = ArtifactRef(
                        id=str(value["id"]),
                        kind=str(value["kind"]),
                        version=int(value["version"]),
                    )
                    stored = artifact_store.require(reference)
                except (KeyError, TypeError, ValueError):
                    continue
                if (
                    reference.kind not in {"analysis_run", "figure", "table"}
                    or stored.status != "active"
                    or reference.id in attached_output_ids
                ):
                    continue
                event_state = append_conversation_event(
                    event_state,
                    build_attachment_event(
                        actor=agent_config.agent_name,
                        user_turn_hash=user_turn_hash,
                        artifact_id=reference.id,
                        relationship="output",
                        parent_event_id=assistant_event_id,
                        status="available",
                    ),
                )
                attached_output_ids.add(reference.id)
            patch.update(
                {
                    "artifacts": event_state["artifacts"],
                    "meta": event_state["meta"],
                    "final_response": final_response,
                }
            )
    return patch


def _route_model_output(state: dict[str, Any]) -> str:
    if state.get("terminal_error"):
        return "finish"
    phase = str(
        dict(state.get("model_output_state") or {}).get("phase")
        or "idle"
    )
    if phase == "awaiting_user":
        return "gate"
    if phase in {"automatic", "authorized"}:
        return "model"
    if state.get("completion_blocked"):
        return "model"
    latest = list(state.get("messages") or [])[-1]
    return "tools" if getattr(latest, "tool_calls", None) else "finish"


def _model_output_gate(
    state: dict[str, Any],
    *,
    agent_config: EpiAgentRuntimeConfig,
) -> dict[str, Any]:
    cancellation_point()
    profile = agent_config.model_profile
    incremental_cost = profile.incremental_output_cost_display
    if incremental_cost is None:
        cost_sentence = (
            "Continuing with another "
            f"{profile.user_output_token_increment:,} tokens will incur "
            "additional output charges (pricing unavailable for this model)."
        )
    else:
        cost_sentence = (
            "Continuing with another "
            f"{profile.user_output_token_increment:,} tokens may cost "
            f"up to an additional {incremental_cost} in output charges."
        )
    try:
        decision = interrupt(
            {
                "type": "model_output_limit",
                "model_id": profile.model_id,
                "model_label": profile.label,
                "automatic_token_ceiling": (
                    profile.automatic_output_token_ceiling
                ),
                "continuation_tokens": profile.user_output_token_increment,
                "additional_output_cost": incremental_cost or "unknown",
                "message": (
                    f"{profile.label} reached its "
                    f"{profile.automatic_output_token_ceiling:,}-token turn "
                    f"limit. {cost_sentence}"
                ),
                "actions": ["continue", "cancel"],
            }
        )
    finally:
        cancellation_point()
    output_state = dict(state.get("model_output_state") or {})
    if decision == {"action": "cancel"}:
        output_state.update(
            {
                "phase": "cancelled",
                "terminal_outcome": "cancelled",
            }
        )
        return {
            "completion_blocked": False,
            "final_response": None,
            "terminal_control": {
                "status": "cancelled",
                "reason": "Model continuation cancelled.",
            },
            "model_output_state": output_state,
        }
    if decision != {"action": "continue"}:
        return _model_output_error_patch(
            output_state,
            code="INVALID_MODEL_OUTPUT_DECISION",
            message="Invalid model output decision.",
        )
    if output_state.get("user_increment_consumed"):
        return _model_output_error_patch(
            output_state,
            code="MODEL_OUTPUT_LIMIT_EXHAUSTED",
            message="The continuation increment was already used.",
        )
    output_state.update(
        {
            "phase": "authorized",
            "user_increment_consumed": True,
        }
    )
    return {
        "completion_blocked": True,
        "model_output_state": output_state,
    }


def _route_model_output_gate(state: dict[str, Any]) -> str:
    if state.get("terminal_control") or state.get("terminal_error"):
        return "finish"
    return "model"


def _batch_error_messages(
    calls: list[dict[str, Any]],
) -> tuple[list[ToolMessage], str]:
    error = _with_recovery_instruction(
        ToolExecutionError(
            "INVALID_TOOL_BATCH",
            (
                "Interrupting and state-changing tools must be called alone; "
                "only read-only tools may be batched."
            ),
            recoverable=True,
        )
    )
    return (
        [
            ToolMessage(
                content=_tool_error_content(error),
                tool_call_id=call["id"],
                name=call["name"],
                status="error",
            )
            for call in calls
        ],
        json.dumps(
            {
                "code": error.code,
                "tools": [
                    {"arguments": call["args"], "name": call["name"]}
                    for call in calls
                ],
            },
            default=str,
            sort_keys=True,
        ),
    )


def _execute_tools(
    state: dict[str, Any],
    config: RunnableConfig,
    *,
    agent_config: EpiAgentRuntimeConfig,
) -> dict[str, Any]:
    calls = list(list(state.get("messages") or [])[-1].tool_calls)
    thread_id = _activity_thread_id(config)
    artifact_store = StateArtifactStore.from_state(state)
    context = agent_config.context_factory(state, config, artifact_store)
    failures = list(state.get("failure_signatures") or [])
    failures_before_batch = list(failures)
    batch_failures: list[str] = []
    batch_execution_failures: list[str] = []
    repair_attempted_before_batch = bool(
        state.get("tool_argument_repair_attempted")
    )
    tool_argument_repair_attempted = repair_attempted_before_batch
    invalid_arguments_seen = False
    known_tool_call_seen = False
    feedback_history = [
        dict(entry)
        for entry in list(
            state.get("analysis_review_feedback_history") or []
        )[-20:]
        if isinstance(entry, dict)
    ]
    if len(calls) > 1:
        specs = []
        for call in calls:
            try:
                specs.append(agent_config.registry.spec(call["name"]))
            except ToolExecutionError:
                continue
        if any(spec.interrupting or not spec.read_only for spec in specs):
            messages, signature = _batch_error_messages(calls)
            record_unexecuted(
                agent_config.activity_sink, thread_id, calls, artifact_store,
                status="rejected", error=ToolExecutionError("INVALID_TOOL_BATCH", "Invalid batch", recoverable=True),
            )
            return {
                "messages": messages,
                "artifacts": artifact_store.snapshot(),
                "failure_signatures": [*failures, signature],
            }

    artifact_ids = list(state.get("artifact_ids") or [])
    known_ids = set(artifact_ids)
    refs = list(state.get("current_turn_artifact_refs") or [])
    output_refs = list(state.get("current_turn_output_artifact_refs") or [])
    known_refs = {
        (str(item.get("id") or ""), str(item.get("kind") or ""), item.get("version"))
        for item in refs
        if isinstance(item, dict)
    }
    known_output_refs = {
        (str(item.get("id") or ""), str(item.get("kind") or ""), item.get("version"))
        for item in output_refs
        if isinstance(item, dict) and item.get("kind") != "dataset_plan"
    }
    messages: list[ToolMessage] = []
    terminal_control: dict[str, Any] | None = None
    terminal_error: dict[str, Any] | None = None
    clarification_exchanges: list[dict[str, str]] = []
    conversation_review_decisions: list[ReviewDecisionFields] = []
    tool_state_patch: dict[str, Any] = {}
    for call_index, call in enumerate(calls):
        cancellation_point()
        try:
            capabilities = agent_config.registry.spec(call["name"]).evidence_capabilities
        except ToolExecutionError:
            capabilities = ()
        tracking = ToolTracking(agent_config.activity_sink, thread_id, call, artifact_store)
        name = call["name"]
        arguments = call["args"]
        activity_started = False
        previous = _matching_failed_call(
            [*failures_before_batch, *batch_execution_failures],
            name,
            arguments,
        )
        if name == _PYTHON_TOOL_NAME and (
            _python_policy_repair_exhausted(failures)
            or (
                previous is not None
                and previous.get("code") == _PYTHON_POLICY_BLOCKED_CODE
            )
        ):
            error = _python_policy_exhausted_error(executed=False)
            messages.append(error_tool_message(call, error))
            signature = _failure_signature(error.code, name, arguments)
            failures.append(signature)
            batch_failures.append(signature)
            tracking.finish("rejected", error=error)
            continue
        if name == _PYTHON_TOOL_NAME and (
            _python_dependency_repair_exhausted(failures)
            or (
                previous is not None
                and previous.get("code")
                == _PYTHON_DEPENDENCY_MISSING_CODE
            )
        ):
            error = _python_dependency_exhausted_error(executed=False)
            messages.append(error_tool_message(call, error))
            signature = _failure_signature(error.code, name, arguments)
            failures.append(signature)
            batch_failures.append(signature)
            tracking.finish("rejected", error=error)
            continue
        if previous is not None:
            error = ToolExecutionError(
                _REPEATED_TOOL_CALL_REJECTED_CODE,
                "This unchanged tool call already failed and was not executed again.",
                recoverable=False,
                details={
                    "previous_error_code": str(
                        previous.get("code") or "TOOL_EXECUTION_FAILED"
                    ),
                    "instruction": _TOOL_FAILURE_FINAL_INSTRUCTION,
                },
            )
            messages.append(error_tool_message(call, error))
            signature = _failure_signature(error.code, name, arguments)
            failures.append(signature)
            batch_failures.append(signature)
            tracking.finish("rejected", error=error)
            continue
        if (
            name == _SQL_REPAIR_TOOL_NAME
            and _sql_repair_budget_exhausted(failures)
        ):
            error = ToolExecutionError(
                _SQL_REPAIR_EXHAUSTED_CODE,
                (
                    "The initial SQL candidate and repairs 1 through 4 were "
                    "already rejected; a sixth candidate was not executed."
                ),
                recoverable=False,
                details={
                    "max_candidate_attempts": _SQL_REPAIR_CANDIDATE_LIMIT,
                    "candidate_attempt": _SQL_REPAIR_CANDIDATE_LIMIT + 1,
                    "repairs_remaining": 0,
                    "executed": False,
                },
            )
            messages.append(error_tool_message(call, error))
            messages.extend(aborted_tool_messages(calls[call_index + 1 :]))
            tracking.finish("rejected", error=error)
            record_unexecuted(agent_config.activity_sink, thread_id, calls[call_index + 1 :], artifact_store, status="skipped", error=error)
            terminal_error = _terminal_error(error.code, str(error))
            break
        dependency_retry = (
            name == _PYTHON_TOOL_NAME
            and _python_dependency_repair_attempts(failures)
            >= _PYTHON_DEPENDENCY_REPAIR_LIMIT
            and not _python_dependency_repair_exhausted(failures)
        )
        try:
            cancellation_point()
            agent_config.registry.spec(name)
            known_tool_call_seen = True
            activity_started = True
            notify_activity(
                agent_config.activity_sink,
                "tool_started",
                thread_id,
                call["id"],
                name,
            )
            try:
                with tracking.capture_reads():
                    result = agent_config.registry.invoke(
                        name,
                        arguments,
                        context=context,
                    )
            finally:
                cancellation_point()
        except GraphInterrupt:
            tracking.finish("interrupted")
            raise
        except RunCancelled:
            tracking.finish("cancelled")
            raise
        except ToolExecutionError as error:
            if dependency_retry and bool(
                dict(error.details or {}).get("execution_started")
            ):
                retry_details = dict(error.details or {})
                retry_details.update(
                    {
                        "retry_error_code": error.code,
                        "retry_error_message": str(error),
                    }
                )
                error = _python_dependency_exhausted_error(
                    details=retry_details,
                    executed=True,
                )
            elif (
                name == _PYTHON_TOOL_NAME
                and error.code == _PYTHON_POLICY_BLOCKED_CODE
            ):
                details = dict(error.details or {})
                if (
                    _python_policy_repair_attempts(failures)
                    >= _PYTHON_POLICY_REPAIR_LIMIT
                ):
                    error = _python_policy_exhausted_error(
                        details=details,
                        executed=False,
                    )
                else:
                    details.update(
                        {
                            "instruction": (
                                "Remove every reported policy violation, then "
                                "submit one changed corrected-code call."
                            ),
                            "repair_attempts_remaining": 1,
                            "repair_required": True,
                        }
                    )
                    error = ToolExecutionError(
                        error.code,
                        str(error),
                        recoverable=True,
                        details=details,
                    )
            if (
                name == _PYTHON_TOOL_NAME
                and error.code == _PYTHON_DEPENDENCY_MISSING_CODE
            ):
                details = dict(error.details or {})
                if (
                    _python_dependency_repair_attempts(failures)
                    >= _PYTHON_DEPENDENCY_REPAIR_LIMIT
                ):
                    error = _python_dependency_exhausted_error(
                        details=details,
                        executed=True,
                    )
                else:
                    details.update(
                        {
                            "instruction": (
                                "Retry custom Python once with changed code "
                                "using only installed packages, and only when "
                                "the alternative is scientifically equivalent. "
                                "Do not force an unsuitable workaround, silently "
                                "change the requested method, or make up results. "
                                "Do not invent results. "
                                "If no valid alternative exists, do not call "
                                "custom Python again; give a concise package "
                                "warning with the reason and state that no result "
                                "was produced."
                            ),
                            "repair_attempts_remaining": 1,
                            "repair_required": True,
                        }
                    )
                    error = ToolExecutionError(
                        error.code,
                        str(error),
                        recoverable=True,
                        details=details,
                    )
            if error.code == "INVALID_ARGUMENTS":
                invalid_arguments_seen = True
                details = dict(error.details or {})
                if repair_attempted_before_batch:
                    details["repair_attempts_remaining"] = 0
                    error = ToolExecutionError(
                        _TOOL_ARGUMENT_REPAIR_EXHAUSTED_CODE,
                        (
                            "The model produced invalid tool arguments after "
                            "its one repair attempt."
                        ),
                        recoverable=False,
                        details=details,
                    )
                else:
                    details.update(
                        {
                            "instruction": (
                                "Call this tool once more with arguments "
                                "matching its advertised schema. Do not "
                                "repeat the rejected arguments."
                            ),
                            "repair_required": True,
                            "repair_attempts_remaining": 1,
                        }
                    )
                    error = ToolExecutionError(
                        error.code,
                        str(error),
                        recoverable=True,
                        details=details,
                    )
                    tool_argument_repair_attempted = True
            if (
                name == _SQL_REPAIR_TOOL_NAME
                and error.code == _SQL_REPAIR_ERROR_CODE
            ):
                candidate_attempt = _sql_repair_attempts(failures) + 1
                details = dict(error.details or {})
                details.update(
                    {
                        "candidate_attempt": candidate_attempt,
                        "max_candidate_attempts": _SQL_REPAIR_CANDIDATE_LIMIT,
                        "repairs_remaining": max(
                            0,
                            _SQL_REPAIR_CANDIDATE_LIMIT - candidate_attempt,
                        ),
                        "executed": False,
                    }
                )
                error = ToolExecutionError(
                    error.code,
                    str(error),
                    recoverable=error.recoverable,
                    details=details,
                )
            error = _with_recovery_instruction(error)
            messages.append(error_tool_message(call, error))
            signature = _failure_signature(
                error.code, name, arguments,
                repair_fields=dict(error.details or {}).get("repair_fields"),
            )
            failures.append(signature)
            batch_failures.append(signature)
            if activity_started and error.code != "INVALID_ARGUMENTS":
                batch_execution_failures.append(signature)
            tracking.finish("error", error=error)
            if not error.recoverable:
                record_unexecuted(agent_config.activity_sink, thread_id, calls[call_index + 1 :], artifact_store, status="skipped", error=error)
                messages.extend(
                    aborted_tool_messages(calls[call_index + 1 :])
                )
                terminal_error = _terminal_error(error.code, str(error))
                break
            if activity_started:
                notify_activity(
                    agent_config.activity_sink,
                    "tool_recoverable_failure",
                    thread_id,
                    call["id"],
                )
            continue
        except Exception as exc:
            _LOGGER.exception(
                "Unexpected registered tool failure",
                extra={
                    "tool_name": name,
                    "tool_call_id": str(call["id"]),
                    "thread_id": thread_id,
                },
            )
            error = internal_tool_error()
            tracking.finish("error", error=error)
            record_unexecuted(agent_config.activity_sink, thread_id, calls[call_index + 1 :], artifact_store, status="skipped", error=error)
            messages.append(error_tool_message(call, error))
            messages.extend(aborted_tool_messages(calls[call_index + 1 :]))
            signature = _failure_signature(error.code, name, arguments)
            failures.append(signature)
            batch_failures.append(signature)
            terminal_error = _terminal_error(error.code, str(error))
            terminal_error["tool_failure"] = {
                "tool_name": name,
                "exception_type": type(exc).__name__,
            }
            break

        tracking.finish("success", result=result)
        notify_activity(
            agent_config.activity_sink,
            "tool_completed",
            thread_id,
            call["id"],
            name,
        )
        failures = (
            [
                *_python_turn_failure_signatures(failures_before_batch),
                *batch_failures,
            ]
            if name == _SQL_REPAIR_TOOL_NAME
            else [
                *_persistent_failure_signatures(failures_before_batch),
                *batch_failures,
            ]
        )
        if name == _PYTHON_TOOL_NAME:
            dependency_failures = set(
                _python_dependency_failure_signatures(failures)
            )
            failures = [
                signature
                for signature in failures
                if signature not in dependency_failures
            ]
        reducer_state = {**state, **tool_state_patch}
        tool_state_patch.update(
            agent_config.tool_success_state_reducer(
                reducer_state,
                name,
                arguments,
                result,
            )
        )
        messages.append(
            ToolMessage(
                content=serialize_tool_result(result),
                artifact=result.artifacts,
                tool_call_id=call["id"],
                name=name,
            )
        )
        for reference in result.artifacts:
            reference_key = (reference.id, reference.kind, reference.version)
            if reference_key not in known_refs:
                refs.append(
                    {
                        "id": reference.id,
                        "kind": reference.kind,
                        "version": reference.version,
                    }
                )
                known_refs.add(reference_key)
            if reference.id not in known_ids:
                artifact_ids.append(reference.id)
                known_ids.add(reference.id)
        # Plan mutations run alone. Compare each returned plan with the node's
        # input checkpoint so opening or validating a plan cannot select it.
        prior_files = (state.get("artifacts") or {}).get("files") or {}
        for reference in (*result.artifacts, *result.output_artifacts):
            if reference.kind != "dataset_plan":
                continue
            previous = (prior_files.get(reference.id) or {}).get("content") or {}
            try:
                current = artifact_store.require(reference)
            except (KeyError, ValueError):
                continue
            if (
                previous.get("kind") != current.kind or previous.get("id") != current.id
                or previous.get("version") != current.version or previous.get("status") != current.status
            ):
                selected = asdict(reference)
                if selected in output_refs:
                    output_refs.remove(selected)
                output_refs.append(selected)
        for reference in result.output_artifacts:
            if reference.kind == "dataset_plan":
                continue
            reference_key = (reference.id, reference.kind, reference.version)
            if reference_key not in known_output_refs:
                output_refs.append(
                    {
                        "id": reference.id,
                        "kind": reference.kind,
                        "version": reference.version,
                    }
                )
                known_output_refs.add(reference_key)
        if result.review_feedback_entry is not None:
            feedback_history.append(dict(result.review_feedback_entry))
            feedback_history = feedback_history[-20:]
        if result.clarification_exchange is not None:
            clarification_exchanges.append(
                dict(result.clarification_exchange)
            )
        if result.conversation_review_decision is not None:
            conversation_review_decisions.append(result.conversation_review_decision)
        pending_analysis_references: list[ArtifactRef] = []
        for reference in result.artifacts:
            if reference.kind != "analysis_run":
                continue
            try:
                stored = artifact_store.require(reference)
            except (KeyError, TypeError, ValueError):
                continue
            if stored.status == "pending_review":
                pending_analysis_references.append(reference)
        if (
            pending_analysis_references
            and feedback_history
            and feedback_history[-1].get("action") == "revise"
            and feedback_history[-1].get("replacement_analysis_run")
            is None
        ):
            replacement = pending_analysis_references[-1]
            feedback_history[-1] = {
                **feedback_history[-1],
                "replacement_analysis_run": {
                    "id": replacement.id,
                    "kind": replacement.kind,
                    "version": replacement.version,
                },
            }
        if result.terminal_control is not None:
            terminal_control = {
                "status": result.terminal_control.status,
                "reason": result.terminal_control.reason,
            }

    event_state = {
        "artifacts": artifact_store.snapshot(),
        "meta": dict(state.get("meta") or {}),
    }
    user_turn_hash = str(
        event_state["meta"].get(MetaKeys.LAST_USER_MESSAGE_HASH) or ""
    ).strip() or None
    for exchange in clarification_exchanges:
        event_state = append_conversation_event(
            event_state,
            build_clarification_exchange_event(
                actor=agent_config.agent_name,
                user_turn_hash=user_turn_hash,
                interrupt_id=str(exchange["interrupt_id"]),
                question=str(exchange["question"]),
                reason=str(exchange["reason"]),
                answer=str(exchange["answer"]),
            ),
        )
    for decision in conversation_review_decisions:
        event_state = append_conversation_event(
            event_state,
            build_review_decision_event(
                actor="human",
                user_turn_hash=user_turn_hash,
                **decision,
            ),
        )
    if terminal_control is not None and terminal_control.get("status") == "cancelled":
        event_state = _append_cancelled_dataset_event(
            event_state,
            agent_name=agent_config.agent_name,
            user_turn_hash=user_turn_hash,
            artifact_store=artifact_store,
            artifact_refs=refs,
        )

    if known_tool_call_seen and not invalid_arguments_seen:
        tool_argument_repair_attempted = False

    patch: dict[str, Any] = {
        "messages": messages,
        "artifact_ids": artifact_ids,
        "current_turn_artifact_refs": refs,
        "current_turn_output_artifact_refs": output_refs,
        "artifacts": event_state["artifacts"],
        "meta": event_state["meta"],
        "failure_signatures": failures,
        "tool_argument_repair_attempted": tool_argument_repair_attempted,
        "analysis_review_feedback_history": feedback_history,
        **tool_state_patch,
    }
    if terminal_control is not None:
        patch.update(
            {
                "terminal_control": terminal_control,
            }
        )
    if terminal_error is not None:
        patch.update(
            {
                "terminal_error": terminal_error,
                "completion_blocked": False,
            }
        )
    return patch


def _latest_python_dependency_failure(
    state: dict[str, Any],
) -> dict[str, Any] | None:
    messages = list(state.get("messages") or [])
    if not messages:
        return None
    latest = messages[-1]
    if (
        not isinstance(latest, ToolMessage)
        or latest.name != _PYTHON_TOOL_NAME
        or latest.status != "error"
        or not isinstance(latest.content, str)
    ):
        return None
    try:
        payload = json.loads(latest.content)
    except (TypeError, ValueError):
        return None
    error = payload.get("error") if isinstance(payload, dict) else None
    code = error.get("code") if isinstance(error, dict) else None
    if code in {
        _PYTHON_DEPENDENCY_MISSING_CODE,
        _PYTHON_DEPENDENCY_EXHAUSTED_CODE,
    }:
        return dict(error)
    return None


def _python_dependency_terminal_warning(
    state: dict[str, Any],
) -> str | None:
    error = _latest_python_dependency_failure(state)
    if error is None:
        return None
    details = error.get("details")
    missing_module = ""
    if isinstance(details, dict):
        missing_module = " ".join(
            str(details.get("missing_module") or "").split()
        )[:200]
    subject = (
        f"Package “{missing_module}”"
        if missing_module
        else "The requested Python package"
    )
    return (
        f"{subject} is required by the requested Python execution but is "
        "unavailable. "
        "Add the correct pinned dependency to requirements.txt, restart "
        "Epi-AI-Agent, and retry. No result was produced."
    )


def _restored_revision_plans(state: dict[str, Any]) -> list[dict[str, Any]]:
    """Recover an outstanding revision from its exact recorded user event."""
    artifacts = state.get("artifacts") or {}
    user = next((
        event for event in reversed(artifacts.get("conversation_events") or [])
        if isinstance(event, dict) and event.get("type") == "user"
    ), {})
    request = {key: user.get(key) for key in ("event_id", "user_turn_hash", "text")}
    turn_hash = (state.get("meta") or {}).get(MetaKeys.LAST_USER_MESSAGE_HASH)
    if (
        user.get("actor_role") != "user" or user.get("status") not in (None, "done")
        or any(not isinstance(value, str) or not value.strip() for value in request.values())
        or (turn_hash is not None and turn_hash != request["user_turn_hash"])
    ):
        return []
    requests = [request, *_clarification_revision_requests(artifacts.get("conversation_events") or [])]
    # The revision request is stamped on the first proposal. Later edits and
    # review decisions record the exact predecessor in supersedes.
    proposals = [[] for _ in requests]
    children: dict[tuple[str, int], list[tuple[str, dict[str, Any]]]] = {}
    for artifact_id, record in (artifacts.get("files") or {}).items():
        plan = record.get("content") if isinstance(record, dict) else None
        if not isinstance(plan, dict) or plan.get("kind") != "dataset_plan":
            continue
        provenance = plan.get("provenance")
        if not isinstance(provenance, dict):
            continue
        for candidates, evidence in zip(proposals, requests):
            if provenance.get("revision_request") == evidence:
                candidates.append((artifact_id, plan))
        parent_id, version = provenance.get("supersedes"), plan.get("version")
        if isinstance(parent_id, str) and type(version) is int and version > 1:
            children.setdefault((parent_id, version - 1), []).append((artifact_id, plan))

    pending = next((candidates for candidates in reversed(proposals) if candidates), [])
    matches = []
    visited = set()
    while pending:
        artifact_id, plan = pending.pop()
        if artifact_id in visited:
            continue
        visited.add(artifact_id)
        version = plan.get("version")
        if plan.get("status") == "superseded" and type(version) is int:
            successors = children.get((artifact_id, version))
            if successors:
                pending.extend(successors)
                continue
            # A broken chain is a stale target rather than evidence for some
            # older approved plan.
        if plan.get("status") in {"draft", "approved", "superseded"}:
            matches.append({"id": artifact_id, "kind": "dataset_plan", "version": version})
    return matches


def _latest_plan_output(state: dict[str, Any]) -> dict[str, Any] | None:
    files = (state.get("artifacts") or {}).get("files") or {}
    for ref in reversed(state.get("current_turn_output_artifact_refs") or []):
        if not isinstance(ref, dict):
            continue
        if ref.get("kind") == "dataset_plan":
            return ref
        # A damaged kind tag must not hide an otherwise identifiable plan.
        artifact_id = ref.get("id")
        record = files.get(artifact_id) if isinstance(artifact_id, str) else None
        stored = record.get("content") if isinstance(record, dict) else None
        if isinstance(stored, dict) and stored.get("kind") == "dataset_plan":
            return ref
    return None


def _already_reviewed_pending_dataset(state, store, plan, dataset_ref, current_refs):
    """Only the predecessor of this turn's exact feedback has already had its review."""
    refs = [ref for ref in current_refs if isinstance(ref, dict) and ref.get("kind") == "dataset_review_feedback"]
    meta = state.get("meta") or {}
    turn_hash = meta.get(MetaKeys.LAST_USER_MESSAGE_HASH)
    if not refs or not turn_hash or not meta.get("thread_id"):
        return False
    feedback = dataset_feedback_for_turn(store, plan, thread_id=meta["thread_id"], user_turn_hash=turn_hash)
    return (
        feedback is not None
        and any(ref.get("id") == feedback.id and ref.get("version") == feedback.version for ref in refs)
        and feedback.content["dataset_id"] == dataset_ref.id
        and feedback.content["dataset_version"] == dataset_ref.version
    )


def analysis_completion_issues(state: dict[str, Any]) -> list[str]:
    if _sql_repair_budget_exhausted(
        list(state.get("failure_signatures") or [])
    ):
        return []
    store = StateArtifactStore.from_state(state)
    current_refs = list(state.get("current_turn_artifact_refs") or [])
    selected = _latest_plan_output(state)
    if selected is None:
        matches = _restored_revision_plans(state)
        if len(matches) > 1:
            targets = ",".join(f"{ref['id']}:v{ref['version']}" for ref in matches)
            return [f"dataset_plan_ambiguous_requires_general_request_clarification:{targets}"]
        selected = matches[0] if matches else None
    latest_plan: ArtifactRef | None = None
    if selected is not None:
        plan_id, version = selected.get("id"), selected.get("version")
        if (
            selected.get("kind") != "dataset_plan" or not isinstance(plan_id, str) or not plan_id.strip()
            or type(version) is not int or version < 1
        ):
            return [f"dataset_plan_stale:{plan_id}:v{version}"]
        latest_plan = ArtifactRef(id=plan_id, kind="dataset_plan", version=version)
    else:
        # Historical checkpoints can contain only unclassified evidence refs.
        for value in current_refs:
            if not isinstance(value, dict) or value.get("kind") != "dataset_plan":
                continue
            try:
                latest_plan = ArtifactRef(id=str(value["id"]), kind="dataset_plan", version=int(value["version"]))
            except (KeyError, TypeError, ValueError):
                continue
    if latest_plan is not None:
        try:
            stored_plan = store.require(latest_plan)
        except (KeyError, ValueError):
            return [
                f"dataset_plan_stale:{latest_plan.id}:v{latest_plan.version}"
            ]
        if selected is not None and (
            stored_plan.id != latest_plan.id or stored_plan.status not in {"draft", "approved"}
        ):
            return [f"dataset_plan_stale:{latest_plan.id}:v{latest_plan.version}"]
        if (
            stored_plan.status == "draft"
            and not is_plan_review_revision_reference(stored_plan)
        ):
            if list(stored_plan.content.get("unresolved") or []):
                return [
                    "dataset_plan_unresolved_requires_general_request_clarification:"
                    f"{latest_plan.id}:v{latest_plan.version}"
                ]
            return [
                f"dataset_plan_review_required:{latest_plan.id}:"
                f"v{latest_plan.version}"
            ]
        if stored_plan.status == "approved":
            latest_dataset: tuple[ArtifactRef, Any] | None = None
            for value in current_refs:
                if (
                    not isinstance(value, dict)
                    or value.get("kind") not in _DATASET_ARTIFACT_KINDS
                ):
                    continue
                try:
                    reference = ArtifactRef(
                        id=str(value["id"]),
                        kind=str(value["kind"]),
                        version=int(value["version"]),
                    )
                    dataset = store.require(reference)
                except (KeyError, TypeError, ValueError):
                    continue
                provenance = {
                    **dict(dataset.provenance or {}),
                    **dict(dataset.content.get("provenance") or {}),
                }
                if (
                    provenance.get("plan_id") == latest_plan.id
                    and provenance.get("plan_version")
                    == latest_plan.version
                ):
                    latest_dataset = (reference, dataset)
            if latest_dataset is None:
                return [
                    f"dataset_extraction_required:{latest_plan.id}:"
                    f"v{latest_plan.version}"
                ]

            dataset_ref, dataset = latest_dataset
            if dataset.status == "active":
                pass
            elif dataset.status == "pending_review":
                inspected = False
                for value in current_refs:
                    if (
                        not isinstance(value, dict)
                        or value.get("kind") != "dataset_quality_report"
                    ):
                        continue
                    try:
                        quality = store.require(
                            ArtifactRef(
                                id=str(value["id"]),
                                kind="dataset_quality_report",
                                version=int(value["version"]),
                            )
                        )
                    except (KeyError, TypeError, ValueError):
                        continue
                    quality_dataset = dict(
                        quality.provenance.get("dataset") or {}
                    )
                    if (
                        (
                            quality.content.get("dataset_id")
                            == dataset_ref.id
                            and quality.content.get("dataset_version")
                            == dataset_ref.version
                        )
                        or (
                            quality_dataset.get("id") == dataset_ref.id
                            and quality_dataset.get("version")
                            == dataset_ref.version
                        )
                    ):
                        inspected = True
                        break
                if not inspected:
                    return [
                        f"dataset_inspection_required:{dataset_ref.id}:"
                        f"v{dataset_ref.version}"
                    ]
                if not _already_reviewed_pending_dataset(state, store, stored_plan, dataset_ref, current_refs):
                    return [
                        f"dataset_review_required:{dataset_ref.id}:"
                        f"v{dataset_ref.version}"
                    ]
            else:
                return [
                    f"dataset_extraction_required:{latest_plan.id}:"
                    f"v{latest_plan.version}"
                ]

    latest: ArtifactRef | None = None
    for value in current_refs:
        if not isinstance(value, dict) or value.get("kind") != "analysis_run":
            continue
        try:
            latest = ArtifactRef(
                id=str(value["id"]),
                kind="analysis_run",
                version=int(value["version"]),
            )
        except (KeyError, TypeError, ValueError):
            continue
    if latest is None:
        return []
    try:
        status = store.require(latest).status
    except (KeyError, ValueError):
        return [
            f"analysis_result_stale:{latest.id}:v{latest.version}"
        ]
    if status == "pending_review":
        return [
            f"analysis_result_pending_review:{latest.id}:v{latest.version}"
        ]
    if status == "rejected":
        candidate = str(
            state.get("candidate_final_response") or ""
        ).strip()
        dependency_warning = _python_dependency_terminal_warning(state)
        if dependency_warning is not None and candidate == dependency_warning:
            return []
        if candidate.endswith("?") and candidate.count("?") == 1:
            return []
        return [
            f"analysis_revision_required:{latest.id}:v{latest.version}"
        ]
    return []


def _route_tools_output(state: dict[str, Any]) -> str:
    return "finish" if state.get("terminal_control") or state.get("terminal_error") else "model"


def _append_cancelled_dataset_event(
    event_state: dict[str, Any],
    *,
    agent_name: str,
    user_turn_hash: str | None,
    artifact_store: StateArtifactStore,
    artifact_refs: list[dict[str, Any]],
) -> dict[str, Any]:
    dataset_refs: list[ArtifactRef] = []
    seen_ids: set[str] = set()
    for value in artifact_refs:
        if (
            not isinstance(value, dict)
            or value.get("kind") not in _DATASET_ARTIFACT_KINDS
        ):
            continue
        try:
            reference = ArtifactRef(
                id=str(value["id"]),
                kind=str(value["kind"]),
                version=int(value["version"]),
            )
            stored = artifact_store.require(reference)
        except (KeyError, TypeError, ValueError):
            continue
        if stored.status != "active" or reference.id in seen_ids:
            continue
        dataset_refs.append(reference)
        seen_ids.add(reference.id)
    if not dataset_refs:
        return event_state

    event_state = append_conversation_event(
        event_state,
        build_assistant_event(
            actor=agent_name,
            user_turn_hash=user_turn_hash,
            text=(
                "The analysis workflow was cancelled. The approved dataset "
                "and its SQL provenance remain available below; Python "
                "analysis outputs were not published."
            ),
            status="cancelled",
        ),
    )
    assistant_event_id = str(
        event_state["artifacts"]["conversation_events"][-1]["event_id"]
    )
    for reference in dataset_refs:
        event_state = append_conversation_event(
            event_state,
            build_attachment_event(
                actor=agent_name,
                user_turn_hash=user_turn_hash,
                artifact_id=reference.id,
                relationship="output",
                parent_event_id=assistant_event_id,
                status="available",
            ),
        )
    return event_state


def build_epi_agent_graph(
    *,
    state_schema: type[Any],
    config: EpiAgentRuntimeConfig,
    model: Any | None = None,
    checkpointer: Any | None = None,
) -> CompiledStateGraph:
    if config.max_iterations < 1:
        raise ValueError("max_iterations must be positive")
    if model is None:
        raise ValueError("model is required")
    workflow = StateGraph(state_schema)
    model_node = RunnableLambda(
        partial(_call_model, agent_config=config, model=model),
        afunc=partial(_acall_model, agent_config=config, model=model),
    )
    workflow.add_node(
        "model",
        model_node,
    )
    workflow.add_node(
        "model_output_gate",
        partial(_model_output_gate, agent_config=config),
    )
    workflow.add_node("tools", partial(_execute_tools, agent_config=config))
    workflow.add_edge(START, "model")
    workflow.add_conditional_edges(
        "model",
        _route_model_output,
        {
            "model": "model",
            "gate": "model_output_gate",
            "tools": "tools",
            "finish": END,
        },
    )
    workflow.add_conditional_edges(
        "model_output_gate",
        _route_model_output_gate,
        {"model": "model", "finish": END},
    )
    workflow.add_conditional_edges("tools", _route_tools_output, {"model": "model", "finish": END})
    return workflow.compile(checkpointer=checkpointer).with_config(
        {"recursion_limit": (2 * config.max_iterations) + 8}
    )


__all__ = [
    "ContextPromptError",
    "EpiAgentRuntimeConfig",
    "GenericEpiAgentState",
    "analysis_completion_issues",
    "build_epi_agent_graph",
]
