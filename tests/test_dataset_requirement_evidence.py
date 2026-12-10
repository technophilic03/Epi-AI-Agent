"""Metadata delivery and request identity at the actual participant-tool boundaries."""
from dataclasses import asdict, replace
import json

from langgraph.checkpoint.memory import InMemorySaver
from langgraph.graph import END, START, StateGraph
from langgraph.types import Command
import pytest

from db_rag.catalog import SchemaEvidenceHit
from epi_agent.artifacts import StateArtifactStore
from epi_agent.db_rag.tools import build_db_rag_tool_registry
from epi_agent.nhanes_mcp.provider import BlackSwanSource
from epi_agent.protocol import ToolContext, ToolExecutionError
from epi_agent.studies import StudyBundle, StudyRegistry
from epi_agent.tool_packs.general.clarification import RequestClarificationTool
from graph.conversation_events import append_conversation_event, build_user_event
from utils.artifact_publication import is_published_artifact


class Catalog:
    width = 1

    def inspect_table(self, source, table, *, offset, limit):
        return [SchemaEvidenceHit(source=source, table=table, column=name, text=name * self.width, provenance={})
                for name in ("column_x", "column_y", "column_z")][offset:offset + limit]

    def search_many(self, queries, *, limit):
        return [self.inspect_table("warehouse", "Group", offset=0, limit=limit) for _ in queries]


@pytest.fixture
def ctx():
    studies = StudyRegistry([
        StudyBundle(name, name.title(), None, Catalog(), {"warehouse": object()}, package_version="1")
        for name in ("alpha", "beta")
    ])
    return new_turn(ToolContext(studies, StateArtifactStore(), "t", object()), "First request")


def new_turn(context, text):
    state = append_conversation_event({"artifacts": context.artifact_store.snapshot()},
                                      build_user_event(actor="u", user_turn_hash=None, text=text))
    return replace(context, artifact_store=StateArtifactStore.from_state(state))


def call(ctx, name, **args):
    return build_db_rag_tool_registry(studies=ctx.studies).invoke(name, args, context=ctx)


def search(ctx, study="alpha"):
    return call(ctx, "dbrag-search_catalog", study_id=study, queries=["field"], limit=3)


def field(name="column_x", study="alpha"):
    return dict(study_id=study, source_id="warehouse", table="Group", column=name)


def claim(concept, status, refs=(), fields=()):
    return dict(concept=concept, status=status, fields=list(fields), evidence_refs=list(refs))


def assess(ctx, *claims, study="alpha"):
    ref, = call(ctx, "dbrag-assess_requirements", study_id=study, requirements=list(claims)).artifacts
    return ctx.artifact_store.require(ref)


OPTIONS = dict(question="This free text makes an unsupported claim", reason="Untrusted availability",
               options=[dict(id="narrow", label="Narrow the requested scope"),
                        dict(id="provide", label="Provide additional measurements")])


def test_delivered_field_and_scoped_assessment_survive_native_interrupt(ctx):
    ref = asdict(search(ctx).artifacts[0])
    with pytest.raises(ToolExecutionError, match="assess_requirements"):
        RequestClarificationTool().invoke(OPTIONS, ctx)
    item = assess(ctx, claim("Exposure", "available", [ref], [field()]),
                  claim("Derived score", "candidate_derivation", [ref], [field("column_y")]),
                  claim("Other measure", "not_found", [ref]), claim("Unknown", "not_found"))
    assert item.content["request_key"] == ctx.artifact_store.snapshot()["conversation_events"][-1]["event_id"]
    assert [r["status"] for r in item.content["requirements"]] == [
        "available", "candidate_derivation", "not_found", "unverified"]
    for envelope in ctx.artifact_store.snapshot()["files"].values():
        assert is_published_artifact(envelope) == (envelope["kind"] == "catalog_search")
    assessment_ref = dict(id=item.id, version=item.version, kind=item.kind)

    def clarify(state):
        context = replace(ctx, artifact_store=StateArtifactStore.from_state(state))
        result = RequestClarificationTool().invoke({**OPTIONS, "assessment_ref": assessment_ref}, context)
        return {**state, "exchange": result.clarification_exchange}

    builder = StateGraph(dict)
    builder.add_node("clarify", clarify)
    builder.add_edge(START, "clarify")
    builder.add_edge("clarify", END)
    graph = builder.compile(checkpointer=InMemorySaver())
    config = {"configurable": {"thread_id": "new-request"}}
    state = graph.invoke({"artifacts": ctx.artifact_store.snapshot()}, config)
    pending, = state["__interrupt__"]
    assert not state["artifacts"].get("datasets")
    visible = pending.value["question"] + " " + pending.value["reason"]
    for term in ("alpha", "Exposure", "column_x", "Candidate", "Derived score",
                 "checked metadata", "Other measure", "Unverified", "Unknown"):
        assert term.casefold() in visible.casefold()
    assert OPTIONS["question"] not in visible and OPTIONS["reason"] not in visible
    result = graph.invoke(Command(resume=dict(action="answer", answer="Narrow the requested scope",
                                               _clarification_interrupt_id=pending.id)), config)
    assert result["exchange"]["reason"] == pending.value["reason"]


def test_repair_fabricated_cross_study_and_stale_version(ctx):
    ref = asdict(search(ctx).artifacts[0])
    for citation, requested, study in [(ref, field("absent"), "alpha"),
                                       (ref, field(study="beta"), "beta"),
                                       ({**ref, "version": 2}, field(), "alpha")]:
        with pytest.raises(ToolExecutionError) as failure:
            assess(ctx, claim("Exposure", "available", [citation], [requested]), study=study)
        assert failure.value.recoverable and failure.value.code == "REQUIREMENT_EVIDENCE_REQUIRED"


def test_new_request_requires_fresh_assessment_can_return_to_prior_study(ctx):
    ref = asdict(search(ctx).artifacts[0])
    original = assess(ctx, claim("Exposure", "available", [ref], [field()]))
    moved = new_turn(ctx, "Switch studies")
    search(moved, "beta")
    with pytest.raises(ToolExecutionError, match="current request"):
        RequestClarificationTool().invoke({**OPTIONS, "assessment_ref": dict(
            id=original.id, kind=original.kind, version=original.version)}, moved)
    returned = new_turn(moved, "Return to the first study")
    fresh = assess(returned, claim("Exposure", "available", [ref], [field()]))
    assert fresh.content["request_key"] != original.content["request_key"]


def test_table_page_chain_and_unread_definition_fragments(ctx):
    table = {k: v for k, v in field().items() if k != "column"}
    ctx.studies.require("alpha").catalog.width = 2000
    args = dict(table_ref=table, limit=2, offset=0)
    result = call(ctx, "dbrag-inspect_table", **args)
    ref = asdict(result.artifacts[0])
    assert "definition_part" in json.loads(result.message)
    with pytest.raises(ToolExecutionError):
        assess(ctx, claim("Exposure", "available", [ref], [field()]))
    partial = assess(ctx, claim("Other", "not_found", [ref]))
    assert partial.content["requirements"][0]["status"] == "unverified"
    refs = [ref]
    while more := json.loads(result.message)["next_page"]:
        result = call(ctx, more["tool"], **more["arguments"])
        new = asdict(result.artifacts[0])
        if new not in refs:
            refs.append(new)
    item = assess(ctx, claim("Other", "not_found", refs),
                  claim("Exposure", "available", refs, [field()]))
    assert [r["status"] for r in item.content["requirements"]] == ["not_found", "available"]


def test_mcp_search_and_codebook_prove_only_displayed_fields(ctx, monkeypatch, tmp_path):
    source = BlackSwanSource("2017-2018", tmp_path, None)
    ctx.studies.register(StudyBundle("gamma", "Gamma", None, None, {source.source_id: source}))
    def respond(_, calls):
        if calls[0][0] == "search_variables":
            return [{"cycle": source.cycle, "hits": {"probe": [dict(table="A", column="B", label="Label")]}}]
        return [dict(cycle=source.cycle, table="A", sha256="digest",
                     fields={"B": dict(label="Physical label", values=[]), "C": dict(label="Other", values=[])})]
    monkeypatch.setattr("epi_agent.nhanes_mcp.workflow.provider.run_session", respond)
    found = call(ctx, "nhanes-search", study_id="gamma", queries=["probe"], limit=2)
    book = call(ctx, "nhanes-codebooks", study_id="gamma", tables=["A"], columns=["B"])
    for result in [found, book]:
        ref = asdict(result.artifacts[0])
        physical = dict(study_id="gamma", source_id=source.source_id, table="A", column="B")
        assert assess(ctx, claim("Concept", "available", [ref], [physical]), study="gamma")
        with pytest.raises(ToolExecutionError):
            assess(ctx, claim("Concept", "available", [ref], [{**physical, "column": "C"}]), study="gamma")


def test_review_and_clarification_events_change_request_keys(ctx):
    from graph.conversation_events import build_clarification_exchange_event, build_review_decision_event
    ref = asdict(search(ctx).artifacts[0])
    event_args = dict(actor="human", user_turn_hash="same-turn")
    for event in [build_review_decision_event(**event_args, review_kind="dataset_plan", decision="revise", text="Change"),
                  build_clarification_exchange_event(**event_args, interrupt_id="choice", question="Which?",
                                                     reason="Choose", answer="First")]:
        item = assess(ctx, claim("Observed", "available", [ref], [field()]))
        state = append_conversation_event({"artifacts": ctx.artifact_store.snapshot()}, event)
        ctx = replace(ctx, artifact_store=StateArtifactStore.from_state(state))
        with pytest.raises(ToolExecutionError, match="current request"):
            RequestClarificationTool().invoke({**OPTIONS, "assessment_ref": dict(
                kind=item.kind, id=item.id, version=item.version)}, ctx)


def test_oversized_clarification_is_repairable_before_interrupt(ctx):
    ref = asdict(search(ctx).artifacts[0])
    with pytest.raises(ToolExecutionError, match="clarification"):
        assess(ctx, *(claim(str(i) + "x" * 125, "available", [ref], [field()]) for i in range(20)))


def test_stale_package_cannot_certify_new_request(ctx):
    ref = asdict(search(ctx).artifacts[0])
    other_package = replace(ctx.studies.require("alpha"), package_version="2")
    ctx = replace(ctx, studies=StudyRegistry([other_package]))
    with pytest.raises(ToolExecutionError, match="package"):
        assess(ctx, claim("Other", "not_found", [ref]))
    with pytest.raises(ToolExecutionError, match="package"):
        call(ctx, "dbrag-open_artifact", artifact_id=ref["id"], version=ref["version"])


def test_skipping_initial_table_pages_does_not_prove_a_negative(ctx):
    table = {k: v for k, v in field().items() if k != "column"}
    page = call(ctx, "dbrag-inspect_table", table_ref=table, offset=2, limit=2)
    ref = asdict(page.artifacts[0])
    item = assess(ctx, claim("Other", "not_found", [ref]))
    requirement, = item.content["requirements"]
    assert requirement["status"] == "unverified" and requirement["incomplete"]


def test_mcp_codebook_code_pages_complete_only_when_read_from_start(ctx, monkeypatch, tmp_path):
    source = BlackSwanSource("2017-2018", tmp_path, None)
    ctx.studies.register(StudyBundle("gamma", "Gamma", None, None, {source.source_id: source}))
    codes = [dict(code=str(i), description=str(i), count=str(500 - i)) for i in range(20)]
    book = dict(cycle=source.cycle, table="A", sha256="digest", fields={"B": dict(label="Label", values=codes)})
    monkeypatch.setattr("epi_agent.nhanes_mcp.workflow.provider.run_session", lambda *_: [book])
    args = dict(study_id="gamma", tables=["A"], columns=["B"])
    tail = call(ctx, "nhanes-codebooks", **args, value_offset=18)
    tail_ref = asdict(tail.artifacts[0])
    assert assess(ctx, claim("Other", "not_found", [tail_ref]), study="gamma").content["requirements"][0]["status"] == "unverified"
    head = call(ctx, "nhanes-codebooks", **args)
    refs = [asdict(head.artifacts[0]), tail_ref]
    assert assess(ctx, claim("Other", "not_found", refs), study="gamma").content["requirements"][0]["status"] == "not_found"


def test_real_smoke_scientific_oracle_rejects_wrong_concept_field_mapping():
    from scripts.smoke_dataset_requirement_evidence_real import verify_mappings
    from scripts.smoke_unfulfillable_plan_revision_real import TB
    table = "Baseline Clinical and Demographic Information Cohort A"
    expected = {"SUBJID": "Participant ID", "SEX": "Sex", "AGE": "Age", "HEIGHT": "Height", "WEIGHT": "Weight"}
    catalog = {(TB, table, col): label for col, label in expected.items()}
    def row(concept, status, columns=()):
        return {"concept": concept, "status": status,
                "fields": [dict(study_id=TB, source_id=TB, table=table, column=col) for col in columns],
                "checked_scopes": ["baseline"], "incomplete": [], "evidence_refs": [{"id": "checked"}], "unread_refs": []}
    baseline = [row("Participant ID", "available", ["SUBJID"]), row("Age", "available", ["AGE"]),
                row("Sex", "available", ["SEX"]), row("BMI", "candidate_derivation", ["HEIGHT", "WEIGHT"]),
                row("hs-CRP", "not_found"), row("Survey design variables", "unverified")]
    verify_mappings(baseline, catalog)
    for replacement in [row("Sex", "not_found"), row("Sex", "available", ["AGE"]),
                        row("Sex", "available", ["SEX", "WEIGHT"])]:
        with pytest.raises(AssertionError):
            verify_mappings([*baseline[:2], replacement, *baseline[3:]], catalog)
    with pytest.raises(AssertionError):
        verify_mappings([*baseline[:3], row("BMI", "available", ["HEIGHT"]), *baseline[4:]], catalog)


def test_duplicate_concept_cannot_be_both_available_and_missing(ctx):
    ref = asdict(search(ctx).artifacts[0])
    with pytest.raises(ToolExecutionError, match="once"):
        assess(ctx, claim("Concept", "available", [ref], [field()]), claim(" concept ", "not_found", [ref]))


def test_legacy_metadata_remains_readable_without_certifying_current_package(ctx):
    fresh = search(ctx).artifacts[0]
    historical = ctx.artifact_store.require(fresh).content
    legacy = ctx.artifact_store.save_artifact(kind="catalog_search", content=historical,
                                              provenance={"study_id": "alpha"})
    opened = call(ctx, "dbrag-open_artifact", artifact_id=legacy.id, version=legacy.version)
    assert json.loads(opened.message)["probes"]
    with pytest.raises(ToolExecutionError, match="package"):
        assess(ctx, claim("Physical concept", "available", [asdict(legacy)], [field()]))


def test_downgrade_tells_model_how_to_read_remaining_metadata(ctx):
    table = {k: v for k, v in field().items() if k != "column"}
    result = call(ctx, "dbrag-inspect_table", table_ref=table, offset=0, limit=1)
    ref = asdict(result.artifacts[0])
    result = call(ctx, "dbrag-assess_requirements", study_id="alpha",
                  requirements=[claim("Other", "not_found", [ref])])
    assert "unverified" in result.message and "dbrag-inspect_table" in result.message


def test_mcp_intact_page_with_more_fields_is_not_a_fragmented_definition(ctx, monkeypatch, tmp_path):
    from epi_agent.metadata_evidence import RECEIPT_KIND, records
    source = BlackSwanSource("2017-2018", tmp_path, None)
    ctx.studies.register(StudyBundle("gamma", "Gamma", None, None, {source.source_id: source}))
    book = dict(cycle=source.cycle, table="A", sha256="digest",
                fields={f"F{i}": dict(label="Label", values=[]) for i in range(40)})
    monkeypatch.setattr("epi_agent.nhanes_mcp.workflow.provider.run_session", lambda *_: [book])
    call(ctx, "nhanes-codebooks", study_id="gamma", tables=["A"])
    page, = records(ctx.artifact_store.snapshot(), RECEIPT_KIND)
    assert page["next_page"] and not page["fragmented"]


def test_current_assessment_with_reused_evidence_still_requires_assessment_ref(ctx):
    ref = asdict(search(ctx).artifacts[0])
    returned = new_turn(ctx, "Use that study again")
    assess(returned, claim("Observed", "available", [ref], [field()]))
    with pytest.raises(ToolExecutionError, match="assessment_ref"):
        RequestClarificationTool().invoke(OPTIONS, returned)


def test_activity_names_the_requested_field_check():
    from api.activity_labels import tool_activity_labels
    assert tool_activity_labels("dbrag-assess_requirements").started == "Checking requested fields"


@pytest.mark.parametrize(("code", "description"), [("X" * 81, "short"), ("1", "X" * 121)])
def test_cdc_code_or_description_truncation_stays_unverified(ctx, monkeypatch, tmp_path, code, description):
    source = BlackSwanSource("2017-2018", tmp_path, None)
    ctx.studies.register(StudyBundle("gamma", "Gamma", None, None, {source.source_id: source}))
    book = dict(cycle=source.cycle, table="T", sha256="digest",
                fields={"F": dict(label="Field", values=[dict(code=code, description=description, count="5")])})
    monkeypatch.setattr("epi_agent.nhanes_mcp.workflow.provider.run_session", lambda *_: [book])
    page = call(ctx, "nhanes-codebooks", study_id="gamma", tables=["T"])
    status = assess(ctx, claim("Other", "not_found", [asdict(page.artifacts[0])]), study="gamma")
    assert status.content["requirements"][0]["status"] == "unverified"


def test_current_request_may_reassess_old_study_after_another_study_was_read(ctx):
    alpha = asdict(search(ctx).artifacts[0])
    current = new_turn(ctx, "Compare the two, then return to the first")
    search(current, study="beta")
    result = assess(current, claim("Field X", "available", [alpha], [field()]))
    assert result.content["request_key"] == current.artifact_store.snapshot()["conversation_events"][-1]["event_id"]
    assert result.content["study_id"] == "alpha" and result.content["requirements"][0]["status"] == "available"


def test_missing_and_unread_evidence_get_concept_specific_inspection_guidance(ctx):
    unread = ctx.artifact_store.save_artifact(kind="catalog_search", content={"study_id": "alpha", "source_ids": ["warehouse"]},
                                              provenance={"study_id": "alpha", "package_version": "1"})
    result = call(ctx, "dbrag-assess_requirements", study_id="alpha", requirements=[
        claim("Other measurement", "not_found"), claim("Another concept", "not_found", [asdict(unread)])])
    claims = ctx.artifact_store.require(result.artifacts[0]).content["requirements"]
    assert [c["status"] for c in claims] == ["unverified", "unverified"]
    assert "Search the study metadata for Other measurement" in result.message
    assert "Another concept" in result.message and unread.id in result.message
    assert "Inspect" in result.message


def test_reopened_legacy_metadata_alone_triggers_assessment_guard(ctx):
    from epi_agent.metadata_evidence import RECEIPT_KIND, records
    fresh = search(ctx).artifacts[0]
    historical = ctx.artifact_store.require(fresh).content
    legacy = ctx.artifact_store.save_artifact(kind="catalog_search", content=historical,
                                              provenance={"study_id": "alpha"})
    current = new_turn(ctx, "Reconsider the archived study")
    opened = call(current, "dbrag-open_artifact", artifact_id=legacy.id, version=legacy.version)
    assert json.loads(opened.message)["probes"]
    with pytest.raises(ToolExecutionError, match="assess_requirements"):
        RequestClarificationTool().invoke(OPTIONS, current)
    markers = [p for p in records(current.artifact_store.snapshot(), RECEIPT_KIND)
               if p["source_ref"] == asdict(legacy)]
    assert len(markers) == 1 and markers[0]["package_version"] is None
    assert not markers[0].get("fields") and not markers[0].get("terminal")
    for row in [claim("Known", "available", [asdict(legacy)], [field()]),
                claim("Unknown", "not_found", [asdict(legacy)])]:
        with pytest.raises(ToolExecutionError, match="package"):
            assess(current, row)


@pytest.mark.parametrize("source_kind", ["search", "table", "mcp_search", "mcp_codebook"])
def test_source_replacement_invalidates_negative_citations_and_clarification(ctx, monkeypatch, tmp_path, source_kind):
    if source_kind.startswith("mcp"):
        source = BlackSwanSource("2017-2018", tmp_path, None)
        study = StudyBundle("gamma", "Gamma", None, None, {source.source_id: source}, package_version="1")
        ctx.studies.register(study)
        if source_kind == "mcp_search":
            payload = {"cycle": source.cycle, "hits": {"probe": []}}
            args = dict(queries=["probe"], limit=2)
            tool = "nhanes-search"
        else:
            payload = dict(cycle=source.cycle, table="T", sha256="digest", fields={"C": dict(label="C", values=[])})
            args = dict(tables=["T"])
            tool = "nhanes-codebooks"
        monkeypatch.setattr("epi_agent.nhanes_mcp.workflow.provider.run_session", lambda *_: [payload])
        result = call(ctx, tool, study_id=study.study_id, **args)
    else:
        study = ctx.studies.require("alpha")
        table = {k: v for k, v in field().items() if k != "column"}
        result = search(ctx) if source_kind == "search" else call(ctx, "dbrag-inspect_table", table_ref=table)
    citation = asdict(result.artifacts[0])
    negative = claim("Additional measurement", "not_found", [citation])
    item = assess(ctx, negative, study=study.study_id)
    assert item.content["requirements"][0]["status"] == "not_found"
    replaced = replace(study, data_sources={"replacement": object()})
    ctx = replace(ctx, studies=StudyRegistry([replaced]))
    for status in ("not_found", "unverified"):
        with pytest.raises(ToolExecutionError, match="source"):
            assess(ctx, {**negative, "status": status}, study=study.study_id)
    with pytest.raises(ToolExecutionError, match="source"):
        RequestClarificationTool().invoke({**OPTIONS, "assessment_ref": dict(id=item.id, kind=item.kind,
                                                                              version=item.version)}, ctx)
