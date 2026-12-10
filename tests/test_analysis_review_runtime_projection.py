"""Exercise runtime projection at the real review tool's LangGraph interrupt."""
from copy import deepcopy
from datetime import UTC, datetime
import json

from langgraph.checkpoint.memory import InMemorySaver
from langgraph.graph import END, START, StateGraph
import pytest

from epi_agent.analysis_artifacts import AnalysisRun, save_analysis_run
from epi_agent.artifacts import StateArtifactStore
from epi_agent.protocol import ToolContext
from epi_agent.runtimes.python.models import PythonExecutionProvenance, PythonRuntimeManifest
from epi_agent.studies import StudyRegistry
from epi_agent.tool_packs.analysis.review import AnalysisResultReviewTool
from utils.review_interrupts import project_review_interrupt, validate_bounded_review_view


def hosted_runtime():
    timestamp = datetime(2026, 11, 5, tzinfo=UTC)
    return {
        "environment": PythonRuntimeManifest(
            version="3.12.11", packages=[{"name": "pandas", "version": "2.2.3"}],
            execution_mode="docker_broker", security_boundary="docker",
        ).model_dump(mode="json"),
        "execution": PythonExecutionProvenance(
            owner_storage_key="a" * 64, thread_id="thread", job_id="b" * 32,
            selected_dataset_id=None, code_sha256="c" * 64,
            worker_image_digest="sha256:" + "d" * 64,
            base_image_digest="sha256:" + "d" * 64,
            queued_at=timestamp, started_at=timestamp, finished_at=timestamp,
        ).model_dump(mode="json"),
    }


def interrupt_runtime(runtime):
    store = StateArtifactStore()
    run = AnalysisRun(method="custom_python", specification={"code": "print(55)"},
                      output_text="55\n", runtime=runtime)
    reference = save_analysis_run(store, run, thread_id="thread", status="pending_review")
    context = ToolContext(studies=StudyRegistry(), artifact_store=store, thread_id="thread", policy=None)
    builder = StateGraph(dict)

    def review(state):
        AnalysisResultReviewTool().invoke(
            {"analysis_run_id": reference.id, "analysis_run_version": reference.version}, context,
        )
        return {}

    builder.add_node("review", review)
    builder.add_edge(START, "review")
    builder.add_edge("review", END)
    graph = builder.compile(checkpointer=InMemorySaver())
    result = graph.invoke({}, {"configurable": {"thread_id": "thread"}})
    [event] = result["__interrupt__"]
    projected = project_review_interrupt(event, {"artifacts": store.snapshot()})
    assert projected is not None
    validate_bounded_review_view(projected["view"])
    # Review is suspended and durable evidence remains unchanged.
    assert store.require(reference).status == "pending_review"
    assert store.require(reference).content["runtime"] == runtime
    return projected["view"]["runtime"]


def test_hosted_runtime_survives_real_review_interrupt_and_api_projection():
    runtime = hosted_runtime()
    assert interrupt_runtime(runtime) == runtime


def test_legacy_flat_runtime_is_preserved_and_private_fields_are_redacted():
    runtime = {"language": "R", "version": "4.4.1", "packages": [{"name": "survival", "version": "3.7"}],
               "execution_mode": "guarded_local", "security_boundary": "none", "image": "reviewed-image"}
    assert interrupt_runtime({**runtime, "password": "hidden", "api_key": "hidden"}) == runtime


def test_nested_unknown_and_private_fields_cannot_enter_review():
    expected = hosted_runtime()
    runtime = deepcopy(expected)
    for section in runtime.values():
        section.update(api_key="hidden", password="hidden", path="/hidden", unrecognized={"deep": "hidden"})
    runtime["environment"]["packages"][0].update(api_key="hidden", path="/hidden", unrecognized="hidden")
    assert interrupt_runtime(runtime) == expected


@pytest.mark.parametrize("section,field,value", [
    ("environment", "version", {"api_key": "hidden"}),
    ("environment", "packages", [{"name": {"api_key": "hidden"}, "version": "1"}]),
    ("execution", "thread_id", {"password": "hidden"}),
    ("execution", "terminal_status", "cancelled"),
])
def test_invalid_nested_known_fields_are_not_blindly_forwarded(section, field, value):
    runtime = hosted_runtime()
    runtime[section][field] = value
    projected = interrupt_runtime(runtime)
    assert section not in projected
    other = "execution" if section == "environment" else "environment"
    assert projected[other] == runtime[other]


def test_nested_runtime_strings_and_collections_keep_existing_bounds():
    runtime = hosted_runtime()
    runtime["environment"]["version"] = "v" * 9000
    runtime["environment"]["packages"] = [{"name": "pandas", "version": "2"}] * 501
    projected = interrupt_runtime(runtime)
    assert len(projected["environment"]["version"]) == 8000
    assert len(projected["environment"]["packages"]) == 500


def test_nested_runtime_total_mapping_keeps_existing_bound():
    runtime = hosted_runtime()
    runtime["environment"]["packages"] = [{"name": "n" * 8000, "version": "v" * 8000}] * 50
    projected = interrupt_runtime(runtime)
    assert projected == {"truncated": True, "keys": ["environment", "execution"]}
    assert len(json.dumps(projected)) < 100_000
