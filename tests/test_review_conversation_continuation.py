from __future__ import annotations

import json

from langchain_aws.chat_models.bedrock_converse import _messages_to_bedrock
from langchain_core.messages import AIMessage, HumanMessage, SystemMessage, ToolMessage
from langchain_openai import ChatOpenAI
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.types import Command, interrupt
from pydantic import BaseModel
import pytest

from epi_agent.agent import build_epi_agent_context_prompt
from epi_agent.analysis_artifacts import AnalysisRun, save_analysis_run
from epi_agent.artifacts import StateArtifactStore
from epi_agent.protocol import ToolContext, ToolResult, ToolSpec
from epi_agent.registry import ToolRegistry
from epi_agent.runtime import EpiAgentRuntimeConfig, GenericEpiAgentState, build_epi_agent_graph
from epi_agent.runtimes.python import LocalPythonRuntime
from epi_agent.runtimes.python.models import PythonRuntimeFailure
from epi_agent.studies import StudyRegistry
from epi_agent.tool_call_protocol import follow_up_message_patch
from epi_agent.tool_packs.analysis.python.tools import RunCustomPythonTool
from epi_agent.tool_packs.analysis.review import AnalysisResultReviewTool
from graph.conversation_events import append_conversation_event, build_assistant_event, build_user_event
from graph.state import MetaKeys
from utils.display_history import build_display_history
from utils.model_runtime_profiles import model_runtime_profile


class NoArguments(BaseModel):
    pass


class PendingReview:
    spec = ToolSpec(name="test-plan-review", description="Wait for review.", args_model=NoArguments, interrupting=True)

    def invoke(self, _arguments, _context):
        interrupt({"type": "dataset_plan_review", "view": {}, "artifact": {"id": "plan", "kind": "dataset_plan", "version": 1}})
        return ToolResult(message="Human approved the plan.")


class Replies:
    def __init__(self, messages):
        self.messages = iter(messages)
        self.requests = []

    def bind_tools(self, _schemas):
        return self

    def invoke(self, messages, **_kwargs):
        self.requests.append(messages)
        return next(self.messages)


def pending_call(text="", *, call_id="review-call"):
    return AIMessage(content=text, tool_calls=[{"name": "test-plan-review", "args": {}, "id": call_id}])


def review_graph(model, *, completion_issues=lambda _state: [], tools=(), studies=None):
    studies = studies if studies is not None else StudyRegistry()
    return build_epi_agent_graph(
        state_schema=GenericEpiAgentState,
        model=model,
        checkpointer=InMemorySaver(),
        config=EpiAgentRuntimeConfig(
            agent_name="epi_agent", system_prompt="Answer review questions.",
            registry=ToolRegistry([PendingReview(), *tools]), studies=studies,
            context_factory=lambda _state, _config, store: ToolContext(studies=studies, artifact_store=store, thread_id="review", policy=None),
            model_profile=model_runtime_profile("gpt-5.4"), completion_issues=completion_issues,
            context_prompt_factory=build_epi_agent_context_prompt,
        ),
    )


def run_until_review(
    messages, *, completion_issues=lambda _state: [], pending_artifact=None,
    tools=(), artifacts=None, record_user=True,
):
    graph = review_graph(Replies(messages), completion_issues=completion_issues, tools=tools)
    store = StateArtifactStore(artifacts)
    pending = store.save_artifact(kind=pending_artifact, content={"output_text": "Unapproved numerical result: 42"}, status="pending_review") if pending_artifact else None
    state = {"artifacts": store.snapshot(), "meta": {}}
    if record_user:
        state["meta"][MetaKeys.LAST_USER_MESSAGE_HASH] = "turn"
        state = append_conversation_event(
            state, build_user_event(actor="human", user_turn_hash="turn", text="Explain this field."),
        )
    state.update(messages=[HumanMessage(content="Explain this field.")], artifact_ids=[], iteration_count=0,
                 failure_signatures=[], current_turn_artifact_refs=[{"id": pending.id, "kind": pending.kind, "version": pending.version}] if pending else [], current_turn_output_artifact_refs=[],
                 analysis_review_feedback_history=[], final_response=None)
    config = {"configurable": {"thread_id": "review"}}
    result = graph.invoke(state, config)
    assert result["__interrupt__"]
    return graph, config, graph.get_state(config).values


@pytest.mark.parametrize("text", [
    "WTINT2YR is the interview sample weight. I will keep it selected while you review the plan.",
    [{"type": "thinking", "thinking": "PRIVATE REASONING"}, {"type": "text", "text": "Age is recorded in years."}],
])
def test_commentary_is_visible_before_review_finishes_and_final_remains_separate(text):
    graph, config, state = run_until_review([pending_call(text), AIMessage(content="The requested work is complete.")])
    expected = "Age is recorded in years." if isinstance(text, list) else text
    history = build_display_history(state)
    assert [str(m.content) for m in history] == ["Explain this field.", expected]
    assert "PRIVATE REASONING" not in str([m.content for m in history])
    assert state.get("final_response") is None
    event = state["artifacts"]["conversation_events"][-1]
    assert event["status"] == "commentary" and event["user_turn_hash"] == "turn"
    assert not any(e["type"] == "attachment" for e in state["artifacts"]["conversation_events"])

    done = graph.invoke(Command(resume={"action": "approve"}), config)
    assert done["final_response"] == "The requested work is complete."
    assert [str(m.content) for m in build_display_history(done)] == ["Explain this field.", expected, "The requested work is complete."]
    assert done["artifacts"]["conversation_events"][-1]["status"] == "done"


def test_commentary_survives_completion_guard_before_next_review_interrupt():
    explanation = "SDMVPSU identifies the survey primary sampling unit."
    _, _, state = run_until_review(
        [AIMessage(content=explanation), pending_call()],
        completion_issues=lambda state: ["dataset_plan_review_required:plan:v1"] if state["iteration_count"] == 0 else [],
    )
    assert explanation in [str(m.content) for m in build_display_history(state)]
    assert state.get("final_response") is None
    assert any("WORK_INCOMPLETE" in str(m.content) for m in state["messages"])


def test_empty_tool_text_does_not_create_empty_commentary_bubble():
    _, _, state = run_until_review([pending_call()])
    assert [str(m.content) for m in build_display_history(state)] == ["Explain this field."]


@pytest.mark.parametrize("kind", ["analysis_run", "subset"])
def test_commentary_does_not_publish_text_while_data_or_results_await_approval(kind):
    _, _, state = run_until_review([pending_call("Unapproved numerical result: 42")], pending_artifact=kind)
    assert [str(m.content) for m in build_display_history(state)] == ["Explain this field."]


class FailedPythonRuntime:
    def execute(self, _request, _datasets):
        raise PythonRuntimeFailure(
            "PYTHON_EXECUTION_FAILED", "The calculation failed.",
            category="invalid_output", recoverable=True, execution_started=True,
            details={"partial_output_text": "Unapproved numerical result: 42"},
        )


def failed_python_call(code="print(42); raise RuntimeError('failed')"):
    return AIMessage(content="", tool_calls=[{
        "name": "analysis-run_custom_python",
        "args": {
            "analysis_goal": "Compute an estimate.",
            "code": code,
            "code_summary": "Calculate the estimate.",
            "code_assumptions": "Use local calculations.",
        },
        "id": "python-call",
    }])


@pytest.mark.parametrize("record_user", [True, False])
def test_commentary_does_not_publish_failed_python_output_without_refs(record_user):
    _, _, state = run_until_review(
        [failed_python_call(), pending_call("Unapproved numerical result: 42")],
        tools=[RunCustomPythonTool(FailedPythonRuntime(), runtime_root=None)],
        record_user=record_user,
    )

    assert not state["current_turn_artifact_refs"]
    assert not state["current_turn_output_artifact_refs"]
    tool_error, = [message for message in state["messages"] if isinstance(message, ToolMessage)]
    details = json.loads(tool_error.content)["error"]["details"]
    assert "partial_output_text" not in details
    failed_run = StateArtifactStore.from_state(state).require(details["failed_analysis_run"]["id"])
    assert failed_run.status == "rejected"
    assert failed_run.content["output_text"] == "Unapproved numerical result: 42"
    assert state.get("final_response") is None
    assert not any(
        event.get("status") == "commentary"
        for event in state["artifacts"].get("conversation_events", [])
    )
    if record_user:
        assert [str(m.content) for m in build_display_history(state)] == ["Explain this field."]


def start_user_turn(text, turn_hash, prior_state=None):
    prior_state = prior_state or {}
    event_state = append_conversation_event(
        {
            "artifacts": prior_state.get("artifacts", {}),
            "meta": {**prior_state.get("meta", {}), MetaKeys.LAST_USER_MESSAGE_HASH: turn_hash},
        },
        build_user_event(actor="human", user_turn_hash=turn_hash, text=text),
    )
    return {
        **event_state,
        "messages": follow_up_message_patch(prior_state.get("messages", []), HumanMessage(content=text)),
        "current_turn_artifact_refs": [],
        "current_turn_output_artifact_refs": [],
        "iteration_count": 0,
        "failure_signatures": [],
        "model_output_state": {},
        "final_response": None,
    }


@pytest.mark.parametrize("legacy_stdout", [True, False], ids=["legacy-stdout", "native-exception"])
def test_later_review_explanation_omits_failed_output_from_model_request(tmp_path, legacy_stdout):
    final = "The calculation failed before producing a reviewable result."
    explanation = "The field reports age in years."
    partial_output = "Unapproved numerical result: 42"
    if legacy_stdout:
        runtime = FailedPythonRuntime()
        failed_call = failed_python_call()
    else:
        runtime = LocalPythonRuntime(runtime_root=tmp_path, memory_limit_bytes=None)
        failed_call = failed_python_call(
            "estimate = 19 + 23; raise RuntimeError(f'Unapproved numerical result: {estimate}')",
        )
    failed_call = failed_call.model_copy(
        update={"response_metadata": {"id": "resp_before_failed_run"}},
    )
    intermediate = pending_call(partial_output, call_id="initial-review-call").model_copy(
        update={"response_metadata": {"id": "resp_hidden_interim"}},
    )
    model = Replies([
        failed_call, intermediate, AIMessage(content=final, response_metadata={"id": "resp_prior_final"}),
        pending_call(explanation),
    ])
    graph = review_graph(model, tools=[RunCustomPythonTool(runtime, runtime_root=tmp_path)])
    config = {"configurable": {"thread_id": "review"}}
    first_interrupt = graph.invoke(start_user_turn("Compute an estimate.", "first"), config)
    assert first_interrupt["__interrupt__"]
    assert [str(m.content) for m in build_display_history(first_interrupt)] == ["Compute an estimate."]
    first_turn = graph.invoke(Command(resume={"action": "approve"}), config)
    assert first_turn["final_response"] == final

    original_error, original_success = [message for message in first_turn["messages"] if isinstance(message, ToolMessage)]
    payload = json.loads(original_error.content)
    details = payload["error"]["details"]
    reference = details["failed_analysis_run"]
    failed = StateArtifactStore.from_state(first_turn).require(reference["id"])
    assert failed.status == "rejected"
    assert failed.content["output_text"] == (partial_output if legacy_stdout else "")
    assert "partial_output_text" not in details
    for request in model.requests[1:]:
        same_turn_error = next(message for message in request if isinstance(message, ToolMessage))
        assert json.loads(same_turn_error.content) == payload
    if not legacy_stdout:
        assert payload["error"]["message"] == partial_output
        assert payload["error"]["code"] == "EXECUTION_FAILED"
        assert details["category"] == "retryable_code"

    checkpointed_error = original_error
    if legacy_stdout:
        # Recreate the message written before stdout was excluded from tool errors.
        details["partial_output_text"] = partial_output
        checkpointed_error = original_error.model_copy(update={"content": json.dumps(payload, sort_keys=True)})
        config = graph.update_state(config, {"messages": [checkpointed_error]})
    checkpoint = graph.get_state(config).values
    checkpointed_success = next(message for message in checkpoint["messages"] if message.id == original_success.id)
    result = graph.invoke(start_user_turn("Explain this field.", "second", checkpoint), config)
    assert result["__interrupt__"]

    request = model.requests[-1]
    sent_error, sent_success = [message for message in request if isinstance(message, ToolMessage)]
    assert sent_error.tool_call_id == checkpointed_error.tool_call_id
    assert sent_error.name == checkpointed_error.name
    assert sent_error.status == "error"
    assert sent_error.id == checkpointed_error.id
    assert json.loads(sent_error.content) == {
        "error": {
            "code": payload["error"]["code"],
            "message": "A prior Python run failed without producing an approved result.",
            "recoverable": True,
            "details": {
                "category": details["category"],
                "execution_started": True,
                "failed_analysis_run": reference,
            },
        },
    }
    assert sent_success == checkpointed_success
    assert all(partial_output not in str(message.content) for message in request)
    assert any(message.content == final for message in request)

    # Request construction is local and exercises LangChain's actual previous-response compaction.
    openai = ChatOpenAI(
        model="gpt-5.4", api_key="offline-test", use_responses_api=True, use_previous_response_id=True,
    )
    wire_payload = openai._get_request_payload(request)
    assert wire_payload["previous_response_id"] == "resp_before_failed_run"
    assert partial_output not in json.dumps(wire_payload)
    assert {
        (item["type"], item["call_id"])
        for item in wire_payload["input"] if "call_id" in item
    } == {
        ("function_call_output", "python-call"),
        ("function_call", "initial-review-call"),
        ("function_call_output", "initial-review-call"),
    }

    saved_error, saved_success = [message for message in result["messages"] if isinstance(message, ToolMessage)]
    assert saved_error.content == checkpointed_error.content
    assert saved_success == checkpointed_success
    saved_intermediate, = [
        message for message in result["messages"]
        if isinstance(message, AIMessage) and message.tool_calls == intermediate.tool_calls
    ]
    assert saved_intermediate.content == partial_output
    assert saved_intermediate.response_metadata["id"] == "resp_hidden_interim"
    saved_final, = [message for message in result["messages"] if message.content == final]
    assert saved_final.response_metadata["id"] == "resp_prior_final"
    assert StateArtifactStore.from_state(result).require(reference["id"]) == failed
    assert [str(m.content) for m in build_display_history(result)] == [
        "Compute an estimate.", final, "Explain this field.", explanation,
    ]


def test_historical_repair_arguments_cannot_publish_failed_python_output(tmp_path):
    estimate = "Unapproved numerical result: 42"
    final = "Neither calculation produced a reviewable result."
    explanation = "The field reports age in years."
    first_call = failed_python_call(
        "estimate = 19 + 23; raise RuntimeError(f'Unapproved numerical result: {estimate}')",
    ).model_copy(update={"response_metadata": {"id": "resp_before_failure"}})
    tool_name = first_call.tool_calls[0]["name"]
    malformed = AIMessage(content="", invalid_tool_calls=[{
        "name": tool_name, "args": json.dumps({"code_summary": estimate})[:-1],
        "id": "malformed-repair", "error": "Invalid JSON.",
    }])
    repair_args = {
        **first_call.tool_calls[0]["args"],
        "code": "raise RuntimeError('The repair failed.')",
        "code_summary": f"Repair the error reported by the previous run: {estimate}",
    }
    raw_args = json.dumps(repair_args)
    repair = AIMessage(
        content=[{
            "type": "function_call", "call_id": "repair-python", "id": "fc_repair",
            "name": tool_name, "arguments": raw_args,
        }],
        tool_calls=[{"name": tool_name, "args": repair_args, "id": "repair-python"}],
        additional_kwargs={"tool_calls": [{
            "id": "repair-python", "type": "function",
            "function": {"name": tool_name, "arguments": raw_args},
        }]},
        response_metadata={"id": "resp_repair"},
    )
    blocked_operation = "reported_estimate_42.savefig"
    blocked = AIMessage(
        content="",
        tool_calls=[{
            "name": tool_name, "id": "blocked-repair",
            "args": {**repair_args, "code": f"{blocked_operation}('unused')"},
        }],
    )
    model = Replies([
        first_call, malformed, repair, blocked,
        AIMessage(content=final, response_metadata={"id": "resp_final"}), pending_call(explanation),
    ])
    runtime = LocalPythonRuntime(runtime_root=tmp_path, memory_limit_bytes=None)
    graph = review_graph(model, tools=[RunCustomPythonTool(runtime, runtime_root=tmp_path)])
    config = {"configurable": {"thread_id": "review"}}
    first_turn = graph.invoke(start_user_turn("Compute an estimate.", "first"), config)
    assert first_turn["final_response"] == final

    first_error, repair_error, blocked_error = [
        message for message in first_turn["messages"] if isinstance(message, ToolMessage)
    ]
    assert [first_error.tool_call_id, repair_error.tool_call_id, blocked_error.tool_call_id] == [
        "python-call", "repair-python", "blocked-repair",
    ]
    store = StateArtifactStore.from_state(first_turn)
    for message in (first_error, repair_error):
        error = json.loads(message.content)["error"]
        assert error["code"] == "EXECUTION_FAILED"
        assert store.require(error["details"]["failed_analysis_run"]["id"]).status == "rejected"
    assert json.loads(first_error.content)["error"]["message"] == estimate
    assert json.loads(blocked_error.content)["error"]["code"] == "POLICY_BLOCKED"
    assert blocked_operation in blocked_error.content
    same_turn_request = model.requests[-1]
    same_turn_repair = next(
        message for message in same_turn_request
        if isinstance(message, AIMessage) and message.response_metadata.get("id") == "resp_repair"
    )
    assert same_turn_repair.tool_calls[0]["args"] == repair_args
    assert same_turn_repair.additional_kwargs == repair.additional_kwargs
    assert same_turn_repair.content == repair.content
    assert any(
        estimate in str(message.content) for message in same_turn_request if isinstance(message, SystemMessage)
    )

    result = graph.invoke(start_user_turn("Explain this field.", "second", first_turn), config)
    assert result["__interrupt__"]
    request = model.requests[-1]
    openai = ChatOpenAI(
        model="gpt-5.4", api_key="offline-test", use_responses_api=True, use_previous_response_id=True,
    )
    wire = openai._get_request_payload(request)
    assert wire["previous_response_id"] == "resp_before_failure"
    interaction = [item for item in wire["input"] if item.get("call_id") == "repair-python"]
    assert [item["type"] for item in interaction] == ["function_call", "function_call_output"]
    assert interaction[0]["name"] == tool_name
    assert json.loads(interaction[0]["arguments"]) == {}
    assert estimate not in json.dumps(wire)
    assert blocked_operation not in json.dumps(wire)
    assert final in json.dumps(wire)

    bedrock_messages, bedrock_system = _messages_to_bedrock(request)
    bedrock_blocks = [block for message in bedrock_messages for block in message["content"]]
    assert {"toolUse": {"toolUseId": "repair-python", "name": tool_name, "input": {}}} in bedrock_blocks
    assert any(
        block.get("toolResult", {}).get("toolUseId") == "repair-python" for block in bedrock_blocks
    )
    bedrock_wire = json.dumps([bedrock_messages, bedrock_system])
    assert estimate not in bedrock_wire
    assert blocked_operation not in bedrock_wire

    saved_repair = next(
        message for message in result["messages"]
        if isinstance(message, AIMessage) and message.response_metadata.get("id") == "resp_repair"
    )
    assert saved_repair.tool_calls == repair.tool_calls
    assert saved_repair.content == repair.content
    assert saved_repair.additional_kwargs == repair.additional_kwargs
    assert any(
        estimate in str(message.content)
        for message in result["messages"] if isinstance(message, SystemMessage)
    )
    assert [str(m.content) for m in build_display_history(result)] == [
        "Compute an estimate.", final, "Explain this field.", explanation,
    ]


@pytest.mark.parametrize(
    ("action", "status", "expected_commentary"),
    [("revise", "rejected", []), ("approve", "active", ["The estimate is 42."])],
)
def test_commentary_respects_analysis_result_review_decision(action, status, expected_commentary):
    store = StateArtifactStore()
    run = save_analysis_run(
        store,
        AnalysisRun(method="custom_python", specification={}, runtime={}, output_text="The estimate is 42."),
        thread_id="review", status="pending_review",
    )
    request = AIMessage(content="", tool_calls=[{
        "name": "analysis-request_result_review",
        "args": {"analysis_run_id": run.id, "analysis_run_version": run.version},
        "id": "analysis-review-call",
    }])
    graph, config, _ = run_until_review(
        [request, pending_call("The estimate is 42.")],
        tools=[AnalysisResultReviewTool()], artifacts=store.snapshot(),
    )
    result = graph.invoke(Command(resume={"action": action, "feedback": "Use a different estimator."}), config)
    assert result["__interrupt__"]
    assert StateArtifactStore.from_state(result).require(run).status == status
    assert result["current_turn_artifact_refs"] == [{"id": run.id, "kind": run.kind, "version": run.version}]
    assert result.get("final_response") is None
    assert [
        event["text"] for event in result["artifacts"]["conversation_events"]
        if event.get("status") == "commentary"
    ] == expected_commentary
    assert [str(m.content) for m in build_display_history(result) if isinstance(m, AIMessage)] == expected_commentary


@pytest.mark.parametrize("artifact_time", [None, "invalid timestamp", ""])
def test_rejected_output_requires_valid_timing_to_ignore_on_a_later_turn(artifact_time):
    prior_state = append_conversation_event(
        {"artifacts": {}, "meta": {}},
        build_user_event(actor="human", user_turn_hash="previous", text="Compute an estimate."),
    )
    store = StateArtifactStore.from_state(prior_state)
    rejected = save_analysis_run(
        store,
        AnalysisRun(method="custom_python", specification={}, runtime={}, output_text="The estimate is 42."),
        thread_id="review", status="rejected",
    )
    prior_state = append_conversation_event(
        {"artifacts": store.snapshot(), "meta": prior_state["meta"]},
        build_assistant_event(
            actor="epi_agent", user_turn_hash="previous",
            text="The analysis could not be completed.", status="done",
        ),
    )
    artifacts = prior_state["artifacts"]
    if artifact_time is not None:
        artifacts["files"][rejected.id]["created_at"] = artifact_time
    explanation = "The field reports age in years."
    _, _, state = run_until_review([pending_call(explanation)], artifacts=artifacts)
    assert [str(m.content) for m in build_display_history(state)] == [
        "Compute an estimate.", "The analysis could not be completed.", "Explain this field.",
        *([explanation] if artifact_time is None else []),
    ]


def test_clarification_history_moves_from_exchange_to_final_preserving_commentary():
    state = {"artifacts": {"conversation_events": [
        {"type": "clarification_exchange", "user_turn_hash": "turn", "interrupt_id": "clarification", "question": "Which age?", "reason": "Choose eligibility.", "answer": "40 and older"},
        {"type": "assistant", "user_turn_hash": "turn", "event_id": "interim", "text": "I will explain the field before review.", "status": "commentary"},
    ]}}
    carrier, interim = build_display_history(state)
    assert carrier.content == ""
    trace, = carrier.additional_kwargs["clarifications"]
    assert trace["answer"] == "40 and older"
    assert not interim.additional_kwargs.get("clarifications")
    state["artifacts"]["conversation_events"].append({"type": "assistant", "user_turn_hash": "turn", "event_id": "final", "text": "Complete.", "status": "done"})
    interim, final = build_display_history(state)
    assert not interim.additional_kwargs.get("clarifications")
    assert final.additional_kwargs["clarifications"] == [trace]
