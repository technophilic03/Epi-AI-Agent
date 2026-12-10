"""The graph publishes participant availability only through its validated clarification."""
from dataclasses import replace

from langchain_core.messages import AIMessage, HumanMessage, ToolMessage
import pytest

from epi_agent.artifacts import DatasetPlan, StateArtifactStore
from epi_agent.db_rag.tools import build_db_rag_tool_registry
from epi_agent.tool_packs.general.clarification import RequestClarificationTool
from utils.display_history import build_display_history

from test_dataset_requirement_evidence import OPTIONS, assess, claim, ctx, new_turn, search
from test_review_conversation_continuation import Replies, review_graph
from test_review_output_selection import runtime


def run_call(context, name, args, commentary):
    answer = AIMessage(content=commentary, tool_calls=[{"name": name, "args": args, "id": "c"}])
    model = Replies([answer, AIMessage(content="Finished.")])
    graph = review_graph(model, studies=context.studies, tools=[
        *build_db_rag_tool_registry(studies=context.studies).tools(), RequestClarificationTool(),
    ])
    state = graph.invoke({"messages": [HumanMessage(content="Proceed.")],
                          "artifacts": context.artifact_store.snapshot()},
                         {"configurable": {"thread_id": "review"}})
    visible = [str(m.content) for m in build_display_history(state)]
    return state, visible


@pytest.mark.parametrize("status, valid", [("unverified", True), ("available", False)])
def test_assessment_companion_text_is_private_even_before_discovery(ctx, status, valid):
    text = "The measurement is absent."
    state, visible = run_call(ctx, "dbrag-assess_requirements",
                              {"study_id": "alpha", "requirements": [claim("Measure", status)]}, text)
    result, = [m for m in state["messages"] if isinstance(m, ToolMessage)]
    assert (result.status == "success") is valid
    assert text not in visible


@pytest.mark.parametrize("case", ["canonical", "missing-after-search", "missing-after-assessment",
                                  "explicit-stale", "generic-after-old-search"])
def test_clarification_companion_text_respects_the_current_request(ctx, case):
    args = dict(OPTIONS)
    if case in {"canonical", "missing-after-assessment", "explicit-stale"}:
        item = assess(ctx, claim("Measure", "unverified"))
        if case != "missing-after-assessment":
            args["assessment_ref"] = dict(id=item.id, kind=item.kind, version=item.version)
    else:
        search(ctx)
    if case in {"explicit-stale", "generic-after-old-search"}:
        ctx = new_turn(ctx, "New question")
    text = "This is the assistant's unvalidated explanation."
    state, visible = run_call(ctx, "general-request_clarification", args, text)
    if case in {"canonical", "generic-after-old-search"}:
        question, = state["__interrupt__"]
        assert question.value["type"] == "agent_clarification"
        if case == "canonical":
            assert "Unverified" in question.value["reason"]
    else:
        result, = [m for m in state["messages"] if isinstance(m, ToolMessage)]
        assert result.status == "error"
    assert (text in visible) == (case == "generic-after-old-search")


def test_plan_review_still_publishes_an_explanation_after_participant_assessment(runtime):
    context, reference, _, _ = runtime
    ctx = new_turn(context, "Explain the plan")
    assess(ctx, claim("Measure", "unverified"), study="study")
    plan = DatasetPlan.model_validate(ctx.artifact_store.require(reference).content)
    draft = ctx.artifact_store.save_dataset_plan(plan)
    text = "Each checked variable will be included after approval."
    state, visible = run_call(ctx, "dbrag-request_dataset_plan_review",
                              dict(plan_id=draft.id, version=draft.version), text)
    review, = state["__interrupt__"]
    assert review.value["type"] == "dataset_plan_review" and text in visible


def test_legacy_interrupt_with_no_conversation_events_hides_only_the_companion_text(ctx):
    ctx = replace(ctx, artifact_store=StateArtifactStore())
    item = assess(ctx, claim("Measure", "unverified"))
    args = {**OPTIONS, "assessment_ref": dict(id=item.id, kind=item.kind, version=item.version)}
    text = "Unvalidated availability claim."
    state, visible = run_call(ctx, "general-request_clarification", args, text)
    assert state["__interrupt__"]
    assert text in [m.text for m in state["messages"] if isinstance(m, AIMessage)]
    assert text not in visible
