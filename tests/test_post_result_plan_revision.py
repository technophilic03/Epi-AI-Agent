from dataclasses import asdict, replace
import json

import pytest
from langchain_core.messages import AIMessage, ToolMessage
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.graph import END, START, StateGraph
from langgraph.types import Command

from epi_agent.artifacts import DatasetPlan, StateArtifactStore
from epi_agent.db_rag.tools import build_db_rag_tool_registry
from epi_agent.plan_revisions import follow_up_revision_request
from epi_agent.protocol import ToolExecutionError, serialize_tool_result
from epi_agent.runtime import EpiAgentRuntimeConfig, GenericEpiAgentState, analysis_completion_issues, build_epi_agent_graph
from graph.conversation_events import (
    append_conversation_event,
    build_assistant_event,
    build_clarification_exchange_event,
    build_review_decision_event,
    build_user_event,
)
from test_review_conversation_continuation import Replies, start_user_turn
from test_review_output_selection import runtime
from utils.model_runtime_profiles import model_runtime_profile


def _record_user(context, turn_hash, text, *, status=None):
    return _record_event(context, build_user_event(
        actor="human", user_turn_hash=turn_hash, text=text, status=status,
    ))


def _record_event(context, event):
    state = append_conversation_event({"artifacts": context.artifact_store.snapshot()}, event)
    return replace(context, artifact_store=StateArtifactStore.from_state(state))


def _original_turn(runtime, *, record_thread=True):
    context, reference, _, _ = runtime
    plan = DatasetPlan.model_validate(context.artifact_store.require(reference).content)
    context = replace(context, artifact_store=StateArtifactStore())
    context = _record_user(context, "b918941fac475a0e", "Select age")
    provenance = {"thread_id": context.thread_id} if record_thread else None
    return context, context.artifact_store.save_dataset_plan(
        plan, status="approved", provenance=provenance,
    )


def _record_original_response(context, *, status="done"):
    return _record_event(context, build_assistant_event(
        actor="epi_agent", user_turn_hash="b918941fac475a0e",
        text="The age dataset is ready.", status=status,
    ))


def _follow_up(context, *, status="done", cancelled_turns=0):
    context = _record_original_response(context, status=status)
    for index in range(cancelled_turns):
        context = _record_user(context, f"cancelled-turn-{index}", "Try a different subset.", status="cancelled")
    return _record_user(context, "e1d3d2c430216f09", "Include sex this time.")


def _proposal_arguments(context, prior):
    predecessor = context.artifact_store.require(prior).content
    return {
        "prior_id": prior.id,
        "prior_version": prior.version,
        "plan": {
            **predecessor,
            "goal": "Include sex in the dataset",
            "concepts": [
                *predecessor["concepts"],
                {"concept_id": "sex", "label": "Sex", "fields": [
                    {"source": "source", "table": "participants", "column": "sex"},
                ]},
            ],
        },
    }


def _propose(context, prior):
    return build_db_rag_tool_registry().invoke(
        "dbrag-save_dataset_plan", _proposal_arguments(context, prior),
        context=context,
    ).artifacts[0]


def _review_dataset(context, registry, plan, dataset, decision, *, check_message=None, turn_hash="b918941fac475a0e"):
    arguments = {"dataset_id": dataset.id, "dataset_version": dataset.version}
    report, = registry.invoke("dbrag-inspect_dataset", {
        **arguments, "plan_id": plan.id, "plan_version": plan.version,
    }, context=context).artifacts
    arguments.update(quality_report_id=report.id, quality_report_version=report.version)

    def review(_state):
        result = registry.invoke("dbrag-request_dataset_review", arguments, context=context)
        return {"decision": result.conversation_review_decision, "message": serialize_tool_result(result)}

    builder = StateGraph(dict)
    builder.add_node("review", review)
    builder.add_edge(START, "review")
    builder.add_edge("review", END)
    graph = builder.compile(checkpointer=InMemorySaver())
    config = {"configurable": {"thread_id": context.thread_id}}
    assert graph.invoke({}, config)["__interrupt__"]
    result = graph.invoke(Command(resume=decision), config)
    if check_message is not None:
        check_message(json.loads(result["message"])["message"])
    if result["decision"]:
        context = _record_event(context, build_review_decision_event(
            actor="human", user_turn_hash=turn_hash, **result["decision"],
        ))
    return context


def test_dataset_review_feedback_message_names_exact_approved_plan(runtime):
    context, plan = _original_turn(runtime)
    registry = build_db_rag_tool_registry()
    dataset, *_ = registry.invoke(
        "dbrag-validate_and_extract",
        {"plan_id": plan.id, "plan_version": plan.version, "sql": "SELECT id, age FROM participants"},
        context=context,
    ).artifacts

    def verify(message):
        assert f"approved_plan_id={plan.id} approved_plan_version={plan.version}" in message
        assert f"dataset_id={dataset.id}" in message and "feedback_event_id=" in message

    _review_dataset(context, registry, plan, dataset, {"action": "revise", "feedback": "Change eligibility."},
                    check_message=verify)


@pytest.fixture
def dataset_revision(runtime):
    context, plan = _original_turn(runtime)
    registry = build_db_rag_tool_registry()
    original = registry.invoke(
        "dbrag-validate_and_extract",
        {"plan_id": plan.id, "plan_version": plan.version, "sql": "SELECT id, age FROM participants"},
        context=context,
    ).artifacts[0]
    context = _review_dataset(context, registry, plan, original, {
        "action": "revise", "feedback": "Limit the dataset to participants age 35 or older.",
    })
    return context, plan, original


def test_can_start_nhanes_plan_during_sql_review_with_legacy_plan_envelope(dataset_revision, tmp_path, monkeypatch):
    import pandas as pd
    from epi_agent.nhanes_mcp import provider
    from test_nhanes_python_extraction import exporter

    context, prior, original = dataset_revision
    snapshot = context.artifact_store.snapshot()
    del snapshot["files"][prior.id]["status"]
    cycle, table = "2017-2018", "DEMO_J"
    study, source = f"nhanes-{cycle}", f"blackswan-{cycle}"
    studies = provider.bind_studies(context.studies, {"EPI_NHANES_MCP_CYCLES": cycle,
                                                       "NHANES_MCP_CACHE": str(tmp_path / "cache")})
    exports = []
    monkeypatch.setattr(provider, "run_session", exporter({(cycle, table): pd.DataFrame({"SEQN": [1], "AGE": [40]})}, exports))
    context = replace(context, studies=studies, artifact_store=StateArtifactStore(snapshot))
    registry = build_db_rag_tool_registry(studies=studies)
    registry.invoke("nhanes-codebooks", {"study_id": study, "tables": [table]}, context=context)
    draft, = registry.invoke("dbrag-save_dataset_plan", {"plan": {
        "study_id": study, "goal": "Select ages from NHANES", "required_fields": [dict(source=source, table=table, column="SEQN")],
        "concepts": [{"concept_id": "age", "label": "Age", "fields": [dict(source=source, table=table, column="AGE")]}],
    }}, context=context).artifacts
    assert draft.version == 1 and "revision_of" not in context.artifact_store.require(draft).provenance
    assert context.artifact_store.require(prior).status == "approved"
    assert context.artifact_store.require(original).status == "pending_review"
    assert exports == []


@pytest.mark.parametrize("with_controls", [False, True])
@pytest.mark.parametrize(("restore_sql_only", "damage"), [
    (False, None), (True, None), (True, "missing_feedback"), (True, "missing_execution_id"),
    (True, "missing_plan_version"), (True, "bool_dataset_version"), (True, "partial_feedback_only"),
    (True, "legacy_execution_version_only"), (True, "shadowed_native_dataset"), (True, "conflicting_sql_evidence"),
])
def test_python_feedback_rejects_other_bound_sql_source(runtime, tmp_path, monkeypatch, with_controls, restore_sql_only, damage):
    import pandas as pd
    from epi_agent.nhanes_mcp import provider
    from epi_agent.studies import StudyRegistry
    from test_nhanes_python_extraction import _approve_native, _extract_native, exporter

    ctx, _, _, sql_fields = runtime
    cycle = "2017-2018"
    study = replace(ctx.studies.require("study"), study_id=f"nhanes-{cycle}")
    studies = provider.bind_studies(StudyRegistry([study]), {"EPI_NHANES_MCP_CYCLES": cycle,
                                                             "NHANES_MCP_CACHE": str(tmp_path / "cache")})
    ctx = _record_user(replace(ctx, studies=studies), "b918941fac475a0e", "Select NHANES ages")
    registry = build_db_rag_tool_registry(studies=studies)
    monkeypatch.setattr(provider, "run_session", exporter({(cycle, "DEMO_J"): pd.DataFrame({"SEQN": [1], "AGE": [40]})}, []))
    registry.invoke("nhanes-codebooks", {"study_id": study.study_id, "tables": ["DEMO_J"]}, context=ctx)
    fields = [dict(source=f"blackswan-{cycle}", table="DEMO_J", column=name) for name in ("SEQN", "AGE")]
    plan = {"study_id": study.study_id, "goal": "Select ages", "required_fields": fields[:1],
            "concepts": [dict(concept_id="age", label="Age", fields=fields[1:])]}
    _, prior = _approve_native(ctx, registry, plan)
    dataset = _extract_native(ctx, registry, prior)
    ctx = _review_dataset(ctx, registry, prior, dataset, {"action": "revise", "feedback": "Revise eligibility."})
    if restore_sql_only:
        ctx = replace(ctx, studies=StudyRegistry([study]))
        registry = build_db_rag_tool_registry(studies=ctx.studies)
    candidate = {**plan, "required_fields": sql_fields[:1],
                 "concepts": [dict(concept_id="age", label="Age", fields=sql_fields[1:2])]}
    before = ctx.artifact_store.snapshot()
    identity = before["conversation_events"][-1]["dataset_revision"]
    details = before["files"][identity["feedback_id"]]["content"]["content"]
    if damage == "missing_feedback":
        identity["feedback_id"] = "missing-feedback"
    elif damage == "missing_execution_id":
        del details["extraction_code_id"]
    elif damage == "missing_plan_version":
        del identity["plan_version"]
    elif damage == "bool_dataset_version":
        identity.update(dataset_version=True, feedback_id="missing-feedback")
    elif damage == "partial_feedback_only":
        del identity["dataset_id"]
    elif damage == "legacy_execution_version_only":
        del before["conversation_events"][-1]["dataset_revision"]
        del details["extraction_code_id"]
        details["dataset_id"] = "missing-dataset"
    elif damage == "shadowed_native_dataset":
        identity["feedback_id"] = "missing-feedback"
        before["files"][dataset.id] = {"artifact_id": dataset.id, "kind": "subset", "status": "pending_review",
                                       "content": {"id": dataset.id, "version": dataset.version, "kind": "subset",
                                                   "status": "pending_review", "content": {}, "provenance": {}}}
    elif damage == "conflicting_sql_evidence":
        del details["extraction_code_id"], details["extraction_code_version"]
        sql = {"sql_id": "conflicting-sql", "sql_version": 1}
        details.update(sql)
        before["datasets"][dataset.id]["provenance"].update(sql)
        before["files"][details["quality_report_id"]]["content"]["content"].update(sql)
    ctx = replace(ctx, artifact_store=StateArtifactStore(before))
    serialized = json.dumps(before, sort_keys=True).encode()
    controls = {"prior_id": prior.id, "prior_version": prior.version} if with_controls else {}
    with pytest.raises(ToolExecutionError) as error:
        registry.invoke("dbrag-save_dataset_plan", {"plan": candidate, **controls}, context=ctx)
    expected = "PLAN_REVISION_REVIEW_INVALID" if damage else "NHANES_PLAN_UNSUPPORTED"
    assert error.value.recoverable and error.value.code == expected
    assert json.dumps(ctx.artifact_store.snapshot(), sort_keys=True).encode() == serialized


@pytest.mark.parametrize("record_thread", [True, False])
def test_follow_up_creates_draft_and_preserves_approved_plan_and_active_dataset(runtime, record_thread):
    context, prior = _original_turn(runtime, record_thread=record_thread)
    registry = build_db_rag_tool_registry()
    extracted = registry.invoke(
        "dbrag-validate_and_extract",
        {"plan_id": prior.id, "plan_version": prior.version, "sql": "SELECT id, age FROM participants"},
        context=context,
    ).artifacts[0]
    context.artifact_store.activate_dataset(extracted)
    context = _follow_up(context)
    before = context.artifact_store.snapshot()

    draft = _propose(context, prior)

    after = context.artifact_store.snapshot()
    assert {key: after["files"][key] for key in before["files"]} == before["files"]
    assert after["datasets"] == before["datasets"]
    assert after["active_dataset_id"] == extracted.id
    assert draft.id != prior.id
    assert draft.version == prior.version + 1
    saved = context.artifact_store.require(draft)
    assert saved.status == "draft"
    assert saved.content["goal"] == "Include sex in the dataset"
    assert [concept["concept_id"] for concept in saved.content["concepts"]] == ["age", "sex"]
    assert saved.provenance["revision_of"] == asdict(prior)
    latest_event = before["conversation_events"][-1]
    assert saved.provenance["revision_request"] == {
        key: latest_event[key] for key in ("event_id", "user_turn_hash", "text")
    }

    with pytest.raises(ToolExecutionError) as error:
        registry.invoke(
            "dbrag-validate_and_extract",
            {"plan_id": draft.id, "plan_version": draft.version, "sql": "SELECT id, age, sex FROM participants"},
            context=context,
        )
    assert error.value.code == "PLAN_VERSION_NOT_APPROVED"
    assert context.artifact_store.snapshot() == after


@pytest.mark.parametrize("cancelled_turns", [0, 1, 2])
def test_follow_up_preserves_approved_plan_after_dataset_review_and_replacement(dataset_revision, cancelled_turns):
    context, prior, original = dataset_revision
    registry = build_db_rag_tool_registry()
    replacement = registry.invoke("dbrag-validate_and_extract", {
        "plan_id": prior.id, "plan_version": prior.version,
        "sql": "SELECT id, age FROM participants WHERE age >= 35",
        "predecessor_dataset_id": original.id,
        "predecessor_dataset_version": original.version,
    }, context=context).artifacts[0]
    context = _review_dataset(context, registry, prior, replacement, {"action": "approve"})
    feedback, = context.artifact_store.list_artifacts(kind="dataset_review_feedback")
    assert feedback.status == "active"
    assert context.artifact_store.require(original).status == "superseded"
    assert context.artifact_store.require(replacement).status == "active"
    context = _follow_up(context, cancelled_turns=cancelled_turns)
    before = context.artifact_store.snapshot()

    draft = _propose(context, prior)

    after = context.artifact_store.snapshot()
    assert {key: after["files"][key] for key in before["files"]} == before["files"]
    assert after["datasets"] == before["datasets"]
    assert after["active_dataset_id"] == replacement.id
    assert draft.version == prior.version + 1
    saved = context.artifact_store.require(draft)
    assert saved.status == "draft"
    assert saved.provenance["revision_of"] == asdict(prior)
    assert saved.provenance["revision_request"]["event_id"] == before["conversation_events"][-1]["event_id"]


def _open_plan_review(context, state, plan):
    model = Replies([AIMessage(content="", tool_calls=[{
        "id": "review", "name": "dbrag-request_dataset_plan_review",
        "args": {"plan_id": plan.id, "version": plan.version},
    }])])
    graph = build_epi_agent_graph(
        state_schema=GenericEpiAgentState, model=model, checkpointer=InMemorySaver(),
        config=EpiAgentRuntimeConfig(
            agent_name="epi_agent", system_prompt="Review this plan.",
            model_profile=model_runtime_profile("gpt-5.4"),
            registry=build_db_rag_tool_registry(), studies=context.studies,
            context_factory=lambda _state, _config, store: replace(context, artifact_store=store),
            completion_issues=lambda _state: [],
        ),
    )
    config = {"configurable": {"thread_id": context.thread_id}}
    state = {**state, "artifacts": context.artifact_store.snapshot()}
    result = graph.invoke(state, config)
    review, = result["__interrupt__"]
    assert review.value["type"] == "dataset_plan_review"
    assert review.value["artifact"] == {**asdict(plan), "expected_status": "draft"}
    return graph, config


def test_follow_up_remains_reviewable_after_real_plan_review_cancellation(runtime):
    context, prior = _original_turn(runtime)
    original = context.artifact_store.require(prior)
    registry = build_db_rag_tool_registry()
    dataset = registry.invoke("dbrag-validate_and_extract", {
        "plan_id": prior.id, "plan_version": prior.version, "sql": "SELECT id, age FROM participants",
    }, context=context).artifacts[0]
    context.artifact_store.activate_dataset(dataset)
    dataset_before = context.artifact_store.require(dataset)
    context = _record_original_response(context)

    intermediate = start_user_turn("Try another plan.", "cancelled-by-review", {"artifacts": context.artifact_store.snapshot()})
    context = replace(context, artifact_store=StateArtifactStore.from_state(intermediate))
    unapproved = context.artifact_store.save_dataset_plan(DatasetPlan.model_validate(original.content))
    review, config = _open_plan_review(context, intermediate, unapproved)
    cancelled = review.invoke(Command(resume={"action": "cancel"}), config)
    assert cancelled["terminal_control"]["status"] == "cancelled"
    assert StateArtifactStore.from_state(cancelled).require(unapproved).status == "cancelled"
    middle_events = [event for event in cancelled["artifacts"]["conversation_events"] if event["user_turn_hash"] == "cancelled-by-review"]
    assert [event.get("status") for event in middle_events if event["type"] == "user"] == [None]
    assert not any(event["type"] == "assistant" and event.get("status") == "done" for event in middle_events)

    follow_up = start_user_turn("Include sex this time.", "new-request", cancelled)
    context = replace(context, artifact_store=StateArtifactStore.from_state(follow_up))
    draft = _propose(context, prior)
    saved = context.artifact_store.require(draft)
    assert saved.status == "draft"
    assert saved.provenance["revision_of"] == asdict(prior)
    assert saved.provenance["revision_request"]["user_turn_hash"] == "new-request"
    assert context.artifact_store.require(prior) == original
    assert context.artifact_store.require(dataset) == dataset_before
    assert context.artifact_store.snapshot()["active_dataset_id"] == dataset.id
    _open_plan_review(context, follow_up, draft)


def test_later_user_can_propose_after_an_intervening_error_without_completion(runtime):
    context, prior = _original_turn(runtime)
    context = _record_original_response(context)
    context = _record_user(context, "failed-turn", "Try another plan.")
    context = _record_event(context, {
        "actor": "server", "actor_role": "system", "type": "error", "user_turn_hash": "failed-turn",
        "text": "Run ended with an error.", "error": {"code": "EXECUTION_FAILED"},
    })
    context = _record_user(context, "new-request", "Include sex this time.")
    event = context.artifact_store.snapshot()["conversation_events"][-1]

    evidence = follow_up_revision_request(context, context.artifact_store.require(prior))

    assert evidence == {key: event[key] for key in ("event_id", "user_turn_hash", "text")}
    draft = _propose(context, prior)
    assert context.artifact_store.require(draft).status == "draft"
    assert context.artifact_store.require(prior).status == "approved"


def _assert_unauthorized(context, prior):
    before = context.artifact_store.snapshot()
    with pytest.raises(ToolExecutionError) as error:
        _propose(context, prior)
    assert error.value.code == "PLAN_REVISION_NOT_AUTHORIZED"
    assert context.artifact_store.snapshot() == before


def test_same_turn_plan_revision_remains_blocked(runtime):
    context, prior = _original_turn(runtime)
    _assert_unauthorized(context, prior)


def _clarified_revision(context, *, answer="Include sex this time.", turn_hash="b918941fac475a0e"):
    return _record_event(context, build_clarification_exchange_event(
        actor="epi_agent", user_turn_hash=turn_hash, interrupt_id="change-request",
        question="Keep age only or include sex?", reason="The selected output affects the analysis.",
        answer=answer,
    ))


@pytest.mark.parametrize("with_dataset", [False, True])
def test_current_clarification_authorizes_linked_draft_only(runtime, with_dataset):
    context, prior = _original_turn(runtime)
    registry = build_db_rag_tool_registry()
    if with_dataset:
        dataset, *_ = registry.invoke("dbrag-validate_and_extract", {
            "plan_id": prior.id, "plan_version": prior.version, "sql": "SELECT id, age FROM participants",
        }, context=context).artifacts
        context.artifact_store.activate_dataset(dataset)
    context = _clarified_revision(context)
    before = context.artifact_store.snapshot()

    draft = _propose(context, prior)

    saved = context.artifact_store.require(draft)
    assert saved.status == "draft" and saved.version == prior.version + 1
    assert saved.provenance["revision_of"] == asdict(prior)
    answer = before["conversation_events"][-1]
    assert saved.provenance["revision_request"] == {
        "event_id": answer["event_id"], "user_turn_hash": answer["user_turn_hash"], "text": answer["answer"],
    }
    after = context.artifact_store.snapshot()
    assert {key: after["files"][key] for key in before["files"]} == before["files"]
    assert after.get("datasets") == before.get("datasets")
    assert after.get("active_dataset_id") == before.get("active_dataset_id")
    with pytest.raises(ToolExecutionError) as error:
        registry.invoke("dbrag-validate_and_extract", {
            "plan_id": draft.id, "plan_version": draft.version, "sql": "SELECT id, age, sex FROM participants",
        }, context=context)
    assert error.value.code == "PLAN_VERSION_NOT_APPROVED"


def test_current_clarification_uses_latest_answer(runtime):
    context, prior = _original_turn(runtime)
    context = _clarified_revision(context, answer="Keep age only.")
    context = _clarified_revision(context, answer="Include sex this time.")
    draft = _propose(context, prior)
    assert context.artifact_store.require(draft).provenance["revision_request"]["text"] == "Include sex this time."


@pytest.mark.parametrize("predecessor_has_request", [False, True])
def test_restored_clarification_revision_requires_its_own_review(runtime, predecessor_has_request):
    context, prior = _original_turn(runtime)
    if predecessor_has_request:
        user = context.artifact_store.snapshot()["conversation_events"][-1]
        prior = context.artifact_store.save_dataset_plan(
            DatasetPlan.model_validate(context.artifact_store.require(prior).content), status="approved",
            provenance={"thread_id": context.thread_id, "revision_request": {
                key: user[key] for key in ("event_id", "user_turn_hash", "text")
            }},
        )
    context = _clarified_revision(context)
    draft = _propose(context, prior)
    state = {
        "artifacts": context.artifact_store.snapshot(),
        "meta": {"last_user_message_hash": "b918941fac475a0e"},
        "current_turn_artifact_refs": [asdict(draft), asdict(prior)],
        "current_turn_output_artifact_refs": [],
    }
    assert analysis_completion_issues(state) == [f"dataset_plan_review_required:{draft.id}:v{draft.version}"]


@pytest.mark.parametrize("origin", ["user", "clarification"])
def test_clarification_without_a_replacement_preserves_existing_restored_review(runtime, origin):
    context, prior = _original_turn(runtime)
    if origin == "user":
        context = _follow_up(context)
        turn_hash = "e1d3d2c430216f09"
    else:
        context = _clarified_revision(context)
        turn_hash = "b918941fac475a0e"
    draft = _propose(context, prior)
    context = _clarified_revision(context, turn_hash=turn_hash, answer="Keep that proposal.")
    state = {
        "artifacts": context.artifact_store.snapshot(),
        "meta": {"last_user_message_hash": turn_hash},
        "current_turn_artifact_refs": [asdict(draft), asdict(prior)],
    }
    assert analysis_completion_issues(state) == [f"dataset_plan_review_required:{draft.id}:v{draft.version}"]


@pytest.mark.parametrize(("field", "value"), [
    ("user_turn_hash", "different-turn"), ("actor_role", "assistant"),
    ("answer", " "), ("answer", 17), ("question", ""), ("interrupt_id", " "),
    ("event_id", ""), ("created_at", "invalid"), ("created_at", "2000-01-01T00:00:00+00:00"),
    ("seq", True), ("seq", 1),
])
def test_invalid_current_clarification_does_not_authorize_revision(runtime, field, value):
    context, prior = _original_turn(runtime)
    context = _clarified_revision(context)
    snapshot = context.artifact_store.snapshot()
    snapshot["conversation_events"][-1][field] = value
    _assert_unauthorized(replace(context, artifact_store=StateArtifactStore(snapshot)), prior)


@pytest.mark.parametrize("boundary", ["completed", "new_user", "new_plan", "other_thread"])
def test_clarification_cannot_authorize_outside_its_scope(runtime, boundary):
    context, prior = _original_turn(runtime)
    context = _clarified_revision(context)
    if boundary == "completed":
        context = _record_original_response(context)
    elif boundary == "new_user":
        context = _record_user(context, "new-turn", "Explain the columns.")
    elif boundary == "new_plan":
        prior = context.artifact_store.save_dataset_plan(
            DatasetPlan.model_validate(context.artifact_store.require(prior).content),
            status="approved", provenance={"thread_id": context.thread_id},
        )
    else:
        context = replace(context, thread_id="another-thread")
    _assert_unauthorized(context, prior)


def test_recently_approved_plan_does_not_borrow_earlier_completed_turn(runtime):
    context, prior = _original_turn(runtime)
    context = _follow_up(context)
    plan = DatasetPlan.model_validate(context.artifact_store.require(prior).content)
    current_plan = context.artifact_store.save_dataset_plan(
        plan, status="approved", provenance={"thread_id": context.thread_id},
    )
    _assert_unauthorized(context, current_plan)


def test_cross_thread_plan_is_rejected(runtime):
    context, prior = _original_turn(runtime)
    context = replace(_follow_up(context), thread_id="another-thread")
    _assert_unauthorized(context, prior)


def test_cross_thread_plan_with_matching_dataset_review_feedback_is_rejected(dataset_revision):
    context, prior, _ = dataset_revision
    context = replace(_follow_up(context), thread_id="another-thread")
    _assert_unauthorized(context, prior)


@pytest.mark.parametrize("turn_hash", ["e1d3d2c430216f09", None])
def test_pending_review_feedback_cannot_authorize_a_later_user_turn(dataset_revision, turn_hash):
    context, prior, dataset = dataset_revision
    assert context.artifact_store.require(dataset).status == "pending_review"
    context = _record_user(context, turn_hash, "Include sex this time.")
    _assert_unauthorized(context, prior)


@pytest.mark.parametrize("field", ["dataset_version", "sql_version", "quality_report_version"])
def test_review_feedback_must_match_the_pending_dataset_lineage(dataset_revision, field):
    context, prior, _ = dataset_revision
    feedback, = context.artifact_store.list_artifacts(kind="dataset_review_feedback")
    artifacts = context.artifact_store.snapshot()
    artifacts["files"][feedback.id]["content"]["content"][field] += 1
    context = replace(context, artifact_store=StateArtifactStore(artifacts))
    _assert_unauthorized(context, prior)


def test_feedback_cannot_authorize_revision_after_pending_dataset_is_active(dataset_revision):
    context, prior, dataset = dataset_revision
    context.artifact_store.activate_dataset(dataset)
    _assert_unauthorized(context, prior)


def test_dataset_review_decision_must_belong_to_the_current_turn(dataset_revision):
    context, prior, _ = dataset_revision
    artifacts = context.artifact_store.snapshot()
    artifacts["conversation_events"][-1]["user_turn_hash"] = "not-the-current-user-turn"
    context = replace(context, artifact_store=StateArtifactStore(artifacts))
    _assert_unauthorized(context, prior)


def test_malformed_review_feedback_record_fails_closed(dataset_revision):
    context, prior, _ = dataset_revision
    feedback, = context.artifact_store.list_artifacts(kind="dataset_review_feedback")
    artifacts = context.artifact_store.snapshot()
    artifacts["files"][feedback.id]["content"]["status"] = "unknown"
    context = replace(context, artifact_store=StateArtifactStore(artifacts))
    _assert_unauthorized(context, prior)


def test_assistant_commentary_does_not_complete_a_turn(runtime):
    context, prior = _original_turn(runtime)
    _assert_unauthorized(_follow_up(context, status="commentary"), prior)


@pytest.mark.parametrize(("field", "value"), [
    ("seq", 4), ("created_at", "invalid"), ("event_id", ""), ("user_turn_hash", None),
])
def test_malformed_intervening_user_event_cannot_authorize_a_proposal(runtime, field, value):
    context, prior = _original_turn(runtime)
    context = _record_original_response(context)
    context = _record_user(context, "failed-turn", "Try another plan.")
    context = _record_user(context, "new-request", "Include sex this time.")
    artifacts = context.artifact_store.snapshot()
    artifacts["conversation_events"][2][field] = value
    context = replace(context, artifact_store=StateArtifactStore(artifacts))
    _assert_unauthorized(context, prior)


@pytest.mark.parametrize(("event_index", "field", "value"), [
    (0, "user_turn_hash", "unrelated"),
    (0, "text", 17),
    (1, "actor", None),
    (1, "actor_role", "review"),
    (1, "seq", 3),
    (1, "created_at", "invalid"),
    (2, "user_turn_hash", "b918941fac475a0e"),
    (2, "user_turn_hash", None),
    (2, "event_id", ""),
    (2, "seq", True),
    (2, "text", " "),
    (2, "status", "cancelled"),
])
def test_invalid_event_evidence_is_rejected(runtime, event_index, field, value):
    context, prior = _original_turn(runtime)
    context = _follow_up(context)
    artifacts = context.artifact_store.snapshot()
    artifacts["conversation_events"][event_index][field] = value
    context = replace(context, artifact_store=StateArtifactStore(artifacts))
    _assert_unauthorized(context, prior)


@pytest.mark.parametrize("field", ["created_at", "artifact_id"])
def test_missing_predecessor_file_evidence_is_rejected(runtime, field):
    context, prior = _original_turn(runtime)
    context = _follow_up(context)
    artifacts = context.artifact_store.snapshot()
    artifacts["files"][prior.id].pop(field)
    context = replace(context, artifact_store=StateArtifactStore(artifacts))
    _assert_unauthorized(context, prior)


@pytest.mark.parametrize("null_python_fields", [False, True])
def test_exact_dataset_review_feedback_can_still_authorize_same_turn_revision(dataset_revision, null_python_fields):
    context, prior, _ = dataset_revision
    if null_python_fields:
        snapshot = context.artifact_store.snapshot()
        feedback_id = snapshot["conversation_events"][-1]["dataset_revision"]["feedback_id"]
        snapshot["files"][feedback_id]["content"]["content"].update(extraction_code_id=None, extraction_code_version=None)
        context = replace(context, artifact_store=StateArtifactStore(snapshot))

    draft = _propose(context, prior)

    assert context.artifact_store.require(draft).status == "draft"
    assert context.artifact_store.require(prior).status == "superseded"


def _tool(call_id, name, **args):
    return AIMessage(content="", tool_calls=[{"id": call_id, "name": f"dbrag-{name}", "args": args}])


@pytest.mark.parametrize("evidence", ["open_plan_then_dataset", "open_dataset_then_plan", "validate_then_failed_save"])
def test_new_draft_must_be_reviewed_after_reading_its_predecessor(runtime, evidence):
    context, prior = _original_turn(runtime)
    registry = build_db_rag_tool_registry()
    original, *_ = registry.invoke("dbrag-validate_and_extract", {
        "plan_id": prior.id, "plan_version": prior.version, "sql": "SELECT id, age FROM participants",
    }, context=context).artifacts
    context.artifact_store.activate_dataset(original)
    prior_dataset = context.artifact_store.require(original)
    prior_plan = context.artifact_store.require(prior)
    context = _record_original_response(context)
    state = start_user_turn("Include sex this time.", "current", {"artifacts": context.artifact_store.snapshot()})
    arguments = _proposal_arguments(context, prior)

    def returned(call_id):
        message = next(m for m in reversed(model.requests[-1]) if isinstance(m, ToolMessage) and m.tool_call_id == call_id)
        return json.loads(message.content)["artifacts"][0]

    def replies():
        yield _tool("save", "save_dataset_plan", **arguments)
        if evidence == "validate_then_failed_save":
            yield _tool("validate", "validate_dataset_plan", plan_id=prior.id, plan_version=prior.version)
            yield _tool("invalid", "save_dataset_plan", **{**arguments, "prior_version": prior.version + 99})
        reads = [prior, original] if evidence != "open_dataset_then_plan" else [original, prior]
        yield AIMessage(content="", tool_calls=[
            {"name": "dbrag-open_artifact", "id": f"open-{ref.kind}", "args": {"artifact_id": ref.id, "version": ref.version}}
            for ref in reads
        ])
        yield AIMessage(content="The revised work is complete.")
        draft = returned("save")
        yield _tool("approve-plan", "request_dataset_plan_review", plan_id=draft["id"], version=draft["version"])
        approved = returned("approve-plan")
        yield AIMessage(content="The approved revision is ready.")
        yield _tool("extract", "validate_and_extract", plan_id=approved["id"], plan_version=approved["version"],
                    sql="SELECT id, age, sex FROM participants")
        dataset = returned("extract")
        yield _tool("inspect", "inspect_dataset", plan_id=approved["id"], plan_version=approved["version"],
                    dataset_id=dataset["id"], dataset_version=dataset["version"])
        yield _tool("review-data", "request_dataset_review", dataset_id=dataset["id"], dataset_version=dataset["version"])
        yield AIMessage(content="The revised dataset is ready.")

    model = Replies(replies())
    graph = build_epi_agent_graph(
        state_schema=GenericEpiAgentState, model=model, checkpointer=InMemorySaver(),
        config=EpiAgentRuntimeConfig(
            agent_name="epi_agent", system_prompt="Revise the dataset.", model_profile=model_runtime_profile("gpt-5.4"),
            registry=registry, studies=context.studies, completion_issues=analysis_completion_issues,
            context_factory=lambda _state, _config, store: replace(context, artifact_store=store),
        ),
    )
    config = {"configurable": {"thread_id": context.thread_id}}
    pending = graph.invoke(state, config)
    assert pending.get("final_response") is None
    review, = pending["__interrupt__"]
    draft = returned("save")
    assert review.value["artifact"] == {**draft, "expected_status": "draft"}
    assert pending["current_turn_output_artifact_refs"] == [draft]
    assert analysis_completion_issues(pending) == [f"dataset_plan_review_required:{draft['id']}:v{draft['version']}"]
    before_approval = StateArtifactStore.from_state(pending)
    assert before_approval.require(prior) == prior_plan and before_approval.require(original) == prior_dataset
    assert all(asdict(ref) in pending["current_turn_artifact_refs"] for ref in (prior, original))
    if evidence == "validate_then_failed_save":
        failed = next(m for m in pending["messages"] if isinstance(m, ToolMessage) and m.tool_call_id == "invalid")
        assert json.loads(failed.content)["error"]["code"] == "ARTIFACT_STALE"
    reviewing_dataset = graph.invoke(Command(resume={"action": "approve"}), config)
    approved = returned("approve-plan")
    assert reviewing_dataset["current_turn_output_artifact_refs"][-1] == approved
    assert approved["version"] == draft["version"] + 1
    assert any(f"dataset_extraction_required:{approved['id']}:v{approved['version']}" in str(m.content)
               for m in reviewing_dataset["messages"])
    assert reviewing_dataset["__interrupt__"][0].value["type"] == "dataset_review"
    done = graph.invoke(Command(resume={"action": "approve"}), config)
    assert done["final_response"] == "The revised dataset is ready."
    assert done["artifacts"]["active_dataset_id"] == returned("extract")["id"]
    assert analysis_completion_issues(done) == []
    assert not any(event.get("artifact_id") in {draft["id"], approved["id"]}
                   for event in done["artifacts"]["conversation_events"] if event["type"] == "attachment")


@pytest.mark.parametrize("existing_outputs", [None, []])
def test_restored_checkpoint_matches_the_exact_current_request(runtime, existing_outputs):
    context, prior = _original_turn(runtime)
    context = _follow_up(context)
    draft = _propose(context, prior)
    store = context.artifact_store
    unrelated = store.save_artifact(
        kind="dataset_plan", content=store.require(prior).content, status="draft", version=99,
    )
    state = {
        "artifacts": store.snapshot(),
        "meta": {"last_user_message_hash": "e1d3d2c430216f09"},
        "current_turn_artifact_refs": [asdict(draft), asdict(unrelated), asdict(prior)],
    }
    if existing_outputs is not None:
        state["current_turn_output_artifact_refs"] = existing_outputs
    assert analysis_completion_issues(state) == [f"dataset_plan_review_required:{draft.id}:v{draft.version}"]

    next_turn = start_user_turn("Explain the finished work.", "later", state)
    assert analysis_completion_issues(next_turn) == []
    next_turn["current_turn_artifact_refs"] = [asdict(prior)]
    assert analysis_completion_issues(next_turn) == [f"dataset_extraction_required:{prior.id}:v{prior.version}"]


def test_restored_ambiguous_sibling_drafts_require_an_explicit_planning_action(runtime):
    context, prior = _original_turn(runtime)
    context = _follow_up(context)
    drafts = [_propose(context, prior), _propose(context, prior)]
    state = {"artifacts": context.artifact_store.snapshot(), "current_turn_artifact_refs": [asdict(prior)]}
    issues = analysis_completion_issues(state)
    assert len(issues) == 1 and "ambiguous" in issues[0]
    for draft in drafts:
        assert draft.id in issues[0]
    state["current_turn_output_artifact_refs"] = [asdict(ref) for ref in drafts]
    assert analysis_completion_issues(state) == [f"dataset_plan_review_required:{drafts[-1].id}:v{drafts[-1].version}"]


@pytest.mark.parametrize("field", ["event_id", "user_turn_hash", "text"])
def test_historical_draft_with_partial_request_match_is_not_selected(runtime, field):
    context, prior = _original_turn(runtime)
    context = _follow_up(context)
    draft = _propose(context, prior)
    artifacts = context.artifact_store.snapshot()
    artifacts["files"][draft.id]["content"]["provenance"]["revision_request"][field] = "different"
    assert analysis_completion_issues({
        "artifacts": artifacts, "current_turn_artifact_refs": [asdict(prior)],
    }) == [f"dataset_extraction_required:{prior.id}:v{prior.version}"]


@pytest.mark.parametrize("status", ["draft", "approved"])
def test_restored_checkpoint_follows_superseded_revision_to_its_current_plan(runtime, status):
    context, prior = _original_turn(runtime)
    registry = build_db_rag_tool_registry()
    old_dataset = registry.invoke("dbrag-validate_and_extract", {
        "plan_id": prior.id, "plan_version": prior.version, "sql": "SELECT id, age FROM participants",
    }, context=context).artifacts[0]
    context.artifact_store.activate_dataset(old_dataset)
    context = _follow_up(context)
    first = _propose(context, prior)
    store = context.artifact_store
    content = DatasetPlan.model_validate(store.require(first).content)
    revised = store.save_dataset_plan(content, prior_id=first.id, prior_version=first.version)
    current = store.save_dataset_plan(content, status=status, prior_id=revised.id, prior_version=revised.version)
    refs = [first, revised, current, prior, old_dataset]
    state = {"artifacts": store.snapshot(), "current_turn_artifact_refs": [asdict(ref) for ref in refs]}
    issue = "dataset_plan_review_required" if status == "draft" else "dataset_extraction_required"
    assert analysis_completion_issues(state) == [f"{issue}:{current.id}:v{current.version}"]


def test_restored_revision_resolves_feedback_and_reports_multiple_live_descendants(runtime):
    context, prior = _original_turn(runtime)
    context = _follow_up(context)
    first = _propose(context, prior)
    store = context.artifact_store
    content = DatasetPlan.model_validate(store.require(first).content)
    feedback = store.save_dataset_plan(content, prior_id=first.id, prior_version=first.version, provenance={
        "producer": "dbrag-request_dataset_plan_review", "review_action": "revise", "review_feedback": "Clarify.",
    })
    state = {"artifacts": store.snapshot(), "current_turn_artifact_refs": [asdict(prior)]}
    assert analysis_completion_issues(state) == []
    restored = store.save_dataset_plan(DatasetPlan.model_validate(store.require(prior).content),
                                       prior_id=feedback.id, prior_version=feedback.version)
    assert analysis_completion_issues({**state, "artifacts": store.snapshot()}) == [
        f"dataset_plan_review_required:{restored.id}:v{restored.version}"]
    sibling = _propose(context, prior)
    decision, = analysis_completion_issues({**state, "artifacts": store.snapshot()})
    assert "ambiguous" in decision and restored.id in decision and sibling.id in decision


@pytest.fixture
def successive_dataset_reviews(runtime, monkeypatch):
    from epi_agent.db_rag import reviews
    from epi_agent.runtime import _execute_tools
    ctx, plan = _original_turn(runtime)
    registry = build_db_rag_tool_registry()
    datasets = [registry.invoke("dbrag-validate_and_extract", {
        "plan_id": plan.id, "plan_version": plan.version,
        "sql": "SELECT id, age FROM participants" + order,
    }, context=ctx).artifacts[0] for order in ("", " ORDER BY id NULLS LAST", " ORDER BY age NULLS LAST")]
    assert len({d.id for d in datasets}) == 3
    for d in datasets:
        registry.invoke("dbrag-inspect_dataset", {"plan_id": plan.id, "plan_version": plan.version,
                                                 "dataset_id": d.id, "dataset_version": d.version}, context=ctx)
    runtime_config = EpiAgentRuntimeConfig(
        agent_name="epi_agent", system_prompt="Review", model_profile=model_runtime_profile("gpt-5.4"),
        registry=registry, studies=ctx.studies, context_factory=lambda _state, _config, store: replace(ctx, artifact_store=store),
    )
    state = {"artifacts": ctx.artifact_store.snapshot(), "meta": {"last_user_message_hash": "b918941fac475a0e"}}
    shown = []
    def decide(payload):
        shown.append(payload["artifact"]["id"])
        return {"action": "revise", "feedback": "Revise eligibility."}
    monkeypatch.setattr(reviews, "interrupt", decide)
    for dataset in datasets[:2]:
        call = _tool(dataset.id, "request_dataset_review", dataset_id=dataset.id, dataset_version=dataset.version)
        state = _execute_tools({**state, "messages": [call]}, {"configurable": {"thread_id": ctx.thread_id}},
                               agent_config=runtime_config)
    assert shown == [d.id for d in datasets[:2]]
    ctx = replace(ctx, artifact_store=StateArtifactStore(json.loads(json.dumps(state["artifacts"]))))
    return ctx, plan, datasets


@pytest.mark.parametrize("historical", [True, False])
def test_latest_dataset_review_binds_exact_output(successive_dataset_reviews, historical):
    from epi_agent.plan_revisions import current_dataset_review_feedback
    ctx, plan, (a, b, c) = successive_dataset_reviews
    snapshot = ctx.artifact_store.snapshot()
    reviews = [e for e in snapshot["conversation_events"] if e.get("review_kind") == "dataset"]
    first, second = ctx.artifact_store.list_artifacts(kind="dataset_review_feedback")
    if historical:
        for event in reviews:
            event.pop("dataset_revision", None)
        ctx = replace(ctx, artifact_store=StateArtifactStore(snapshot))
    else:
        assert reviews[-1]["dataset_revision"] == {
            "feedback_id": second.id, "feedback_version": second.version,
            "dataset_id": b.id, "dataset_version": b.version, "plan_id": plan.id, "plan_version": plan.version,
        }
    from graph.conversation_events import ensure_conversation_state
    from utils.display_history import build_display_history
    restored = ensure_conversation_state({"artifacts": json.loads(json.dumps(snapshot))})
    displayed = [m for m in build_display_history(restored) if m.content == "Revise eligibility."]
    assert len(displayed) == 2 and all("dataset_revision" not in m.additional_kwargs for m in displayed)
    stored_plan = ctx.artifact_store.require(plan)
    assert current_dataset_review_feedback(ctx, stored_plan).id == second.id
    qualities = {q.content["dataset_id"]: q for q in ctx.artifact_store.list_artifacts(kind="dataset_quality_report")}
    for dataset, required in ((b, False), (c, True)):
        quality = qualities[dataset.id]
        refs = [asdict(plan), asdict(dataset), {"kind": quality.kind, "id": quality.id, "version": quality.version},
                {"kind": second.kind, "id": second.id, "version": second.version}]
        state = {"artifacts": snapshot, "meta": {"thread_id": ctx.thread_id, "last_user_message_hash": "b918941fac475a0e"},
                 "current_turn_artifact_refs": refs, "current_turn_output_artifact_refs": [asdict(plan)]}
        assert analysis_completion_issues(state) == ([f"dataset_review_required:{dataset.id}:v1"] if required else [])
    assert ctx.artifact_store.require(a).status == "pending_review"


@pytest.mark.parametrize("fault", ["partial", "wrong_feedback", "wrong_version", "wrong_dataset", "wrong_plan", "null", "conflicting_extra", "ambiguous_legacy"])
def test_invalid_dataset_decision_identity_fails_closed(successive_dataset_reviews, fault):
    from epi_agent.plan_revisions import current_dataset_review_feedback
    ctx, plan, (a, b, _) = successive_dataset_reviews
    first, second = ctx.artifact_store.list_artifacts(kind="dataset_review_feedback")
    snapshot = ctx.artifact_store.snapshot()
    event = snapshot["conversation_events"][-1]
    identity = {"feedback_id": second.id, "feedback_version": second.version, "dataset_id": b.id,
                "dataset_version": b.version, "plan_id": plan.id, "plan_version": plan.version}
    event["dataset_revision"] = identity
    if fault == "partial":
        del identity["feedback_id"]
    elif fault == "null":
        event["dataset_revision"] = None
    elif fault == "wrong_feedback":
        identity["feedback_id"] = first.id
    elif fault == "wrong_version":
        identity["feedback_version"] += 1
    elif fault == "wrong_dataset":
        identity["dataset_id"] = a.id
    elif fault == "wrong_plan":
        identity["plan_id"] = "other-plan"
    elif fault == "conflicting_extra":
        identity["feedback_ref"] = {"id": first.id, "version": first.version}
    else:
        del event["dataset_revision"]
        # A damaged legacy snapshot places two otherwise valid feedback artifacts
        # in the second decision's interval.
        snapshot["files"][first.id]["created_at"] = snapshot["files"][second.id]["created_at"]
    ctx = replace(ctx, artifact_store=StateArtifactStore(snapshot))
    assert current_dataset_review_feedback(ctx, ctx.artifact_store.require(plan)) is None

def test_explicit_null_dataset_revision_cannot_be_encoded_as_a_legacy_event():
    with pytest.raises((ValueError, TypeError)):
        append_conversation_event({}, build_review_decision_event(
            actor="human", user_turn_hash="a-turn", review_kind="dataset", decision="revise", text="Revise",
            dataset_revision=None,
        ))
