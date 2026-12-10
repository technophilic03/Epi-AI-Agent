from dataclasses import replace
import json
import os
from pathlib import Path
import shutil

import pandas as pd
import pyreadstat
import pytest
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.graph import END, START, StateGraph
from langgraph.types import Command

from epi_agent.artifacts import DatasetPlan, StateArtifactStore
from epi_agent.db_rag.tools import build_db_rag_tool_registry
from epi_agent.protocol import ToolContext, ToolExecutionError
from epi_agent.studies import StudyRegistry
from utils.user_storage import UserStorageLayout

CYCLE = "2017-2018"
STUDY = "nhanes-" + CYCLE
SOURCE = "blackswan-" + CYCLE


def field(table, column, **extra):
    return dict(source=SOURCE, table=table, column=column, **extra)


def review(ctx, registry, tool, args, decision, *, check_interrupt=None):
    def node(state):
        result = registry.invoke(tool, args, context=ctx)
        return {"refs": [ref.id for ref in result.artifacts]}
    builder = StateGraph(dict)
    builder.add_node("review", node)
    builder.add_edge(START, "review")
    builder.add_edge("review", END)
    graph = builder.compile(checkpointer=InMemorySaver())
    config = {"configurable": {"thread_id": ctx.thread_id}}
    interrupt = graph.invoke({}, config)["__interrupt__"][0]
    if check_interrupt is not None:
        check_interrupt(interrupt)
    return interrupt.value, graph.invoke(Command(resume=decision), config)


@pytest.mark.parametrize(
    ("real", "legacy_approved"),
    [(False, False), (True, False), (False, True)],
    ids=["fixture", "cdc", "legacy-approved"],
)
def test_native_reviews_and_private_mcp_dataset(tmp_path, real, legacy_approved, monkeypatch):
    from epi_agent.nhanes_mcp import provider
    cache = tmp_path / "cache"
    books = cache / CYCLE
    books.mkdir(parents=True)
    raw = tmp_path / "raw"
    raw.mkdir()
    tables = {
        "DEMO_J": pd.DataFrame({"SEQN": [1., 2., 3.], "RIDAGEYR": [19., 25., 50.], "RIAGENDR": [2., 1., 2.]}),
        "RXQ_RX_J": pd.DataFrame({"SEQN": [1., 2., 2., 3.], "RXDDRUG": ["A", "ATORVASTATIN", "A", "A"]}),
        "HSCRP_J": pd.DataFrame({"SEQN": [1., 2., 3.], "LBXHSCRP": [.1, .2, .3]}),
    }
    for table, frame in tables.items():
        if real:
            if not os.getenv("NHANES_TEST_RAW") or not os.getenv("NHANES_TEST_EXTRA"):
                pytest.skip("Provide real CDC fixtures to run public XPT verification")
            root = Path(os.environ["NHANES_TEST_RAW"])
            extra = Path(os.environ["NHANES_TEST_EXTRA"])
            xpt = extra / f"{table}.xpt" if table == "HSCRP_J" else root / "xpt" / f"{table}.XPT"
            html = extra / f"{table}.htm" if table == "HSCRP_J" else root / "codebooks" / f"{table}.htm"
            shutil.copyfile(xpt, raw / f"{table}.XPT")
            shutil.copyfile(html, books / f"{table}.htm")
            tables[table] = pyreadstat.read_xport(xpt)[0]
        else:
            pyreadstat.write_xport(frame, raw / f"{table}.XPT", file_format_version=5)
            (books / f"{table}.htm").write_text("".join(
                f"<dl><dt>Variable Name:</dt><dd>{name}</dd><dt>SAS Label:</dt><dd>{name} variable</dd></dl>"
                for name in frame))
    studies = provider.bind_studies(StudyRegistry(), {
        "EPI_NHANES_MCP_CYCLES": CYCLE, "NHANES_MCP_CACHE": str(cache), "NHANES_MCP_DATA_DIR": str(raw)})
    ctx = ToolContext(studies=studies, artifact_store=StateArtifactStore(), thread_id="thread", policy=None,
                      thread_storage=UserStorageLayout(tmp_path / "runtime").thread("owner", "thread"))
    registry = build_db_rag_tool_registry(studies=studies)
    def invoke(name, **args):
        return registry.invoke(name, args, context=ctx)
    codebooks = invoke("nhanes-codebooks", study_id=STUDY, tables=list(tables)).artifacts
    seq = field("DEMO_J", "SEQN")
    rx = field("RXQ_RX_J", "RXDDRUG")
    hs = field("HSCRP_J", "LBXHSCRP")
    sex = field("DEMO_J", "RIAGENDR")
    age = field("DEMO_J", "RIDAGEYR")
    joins = [dict(name="join", source=SOURCE, left_table="DEMO_J", right_table=t, join_type="inner",
                  key_pairs=[dict(left_column="SEQN", right_column="SEQN")]) for t in ("RXQ_RX_J", "HSCRP_J")]
    content = dict(study_id=STUDY, goal="Adults, recorded atorvastatin, CRP and sex", row_definition="One row per participant",
                   concepts=[dict(concept_id="rx", label="Recorded atorvastatin", fields=[dict(rx, output_column="recorded")]),
                             dict(concept_id="crp", label="CRP", fields=[hs]), dict(concept_id="sex", label="Sex", fields=[sex])],
                   required_fields=[seq], operations=joins,
                   filters=[dict(description="Adults aged 20 or older", value_constraints=[dict(age, operator=">=", value=20)])],
                   reductions=[dict(source=SOURCE, table="RXQ_RX_J", strategy="any_match", group_by=[field("RXQ_RX_J", "SEQN")],
                                    filters=[dict(description="Any recorded generic atorvastatin", value_constraints=[
                                        dict(rx, operator="=", value="ATORVASTATIN")])])])
    if legacy_approved:
        content["concepts"] = content["concepts"][:2]
        content["concepts"][1]["fields"].extend([
            field("DEMO_J", "SEQN", roles=["linkage"]),
            field("HSCRP_J", "SEQN", roles=["linkage"], output_column="hscrp_seqn"),
        ])
        content["source_codebooks"] = {
            ctx.artifact_store.require(ref).content["table"]: ref.id for ref in codebooks
        }
        approved = ctx.artifact_store.save_dataset_plan(
            DatasetPlan.model_validate(content), status="approved"
        )
    else:
        draft = invoke("dbrag-save_dataset_plan", plan=content).artifacts[0]
        invoke("dbrag-validate_dataset_plan", plan_id=draft.id, plan_version=1)
        shown, response = review(ctx, registry, "dbrag-request_dataset_plan_review", {"plan_id": draft.id, "version": 1},
                                 {"action": "approve", "selected_column_keys": [
                                     f"{SOURCE}::RXQ_RX_J::RXDDRUG", f"{SOURCE}::HSCRP_J::LBXHSCRP"]})
        assert "ATORVASTATIN" in str(shown["view"])
        assert "SEQN" in str(shown["view"])
        approved = ctx.artifact_store.require(response["refs"][0])
        assert approved.version == 2
        with pytest.raises(ToolExecutionError) as stale:
            invoke("nhanes-extract", plan_id=draft.id, plan_version=1)
        assert stale.value.code == "PLAN_VERSION_NOT_APPROVED"
    args = dict(plan_id=approved.id, plan_version=approved.version)
    result = invoke("nhanes-extract", **args)
    dataset = next(ctx.artifact_store.require(ref) for ref in result.artifacts if ref.kind == "subset")
    assert dataset.status == "pending_review"
    from epi_agent.datasets import resolve_dataset
    dataset_args = {"dataset_id": dataset.id, "dataset_kind": dataset.kind, "dataset_version": dataset.version}
    with pytest.raises(ToolExecutionError) as pending:
        resolve_dataset(dataset_args, ctx, runtime_root=ctx.thread_storage)
    assert pending.value.code == "DATASET_NOT_SELECTABLE"
    assert Path(dataset.content["path"]).is_relative_to(ctx.thread_storage.root)
    observed = pd.read_parquet(dataset.content["path"]).sort_values("SEQN").reset_index(drop=True)
    demo, rx_frame, hscrp = tables.values()
    grouped = rx_frame.assign(recorded=rx_frame.RXDDRUG.eq("ATORVASTATIN")).groupby("SEQN", as_index=False).recorded.max()
    expected = demo[demo.RIDAGEYR.ge(20)].merge(grouped, on="SEQN").merge(hscrp, on="SEQN")
    expected = expected[["SEQN", "recorded", "LBXHSCRP"]].sort_values("SEQN").reset_index(drop=True)
    if legacy_approved:
        expected["hscrp_seqn"] = expected["SEQN"]
    pd.testing.assert_frame_equal(observed, expected, check_dtype=False)
    assert observed.SEQN.is_unique
    source = dataset.content["provenance"]["nhanes_mcp"]
    assert [call["tool"] for call in source["calls"]] == ["export_source"] * 3
    assert {item["table"]: item["columns"] for item in source["sources"]} == {
        "DEMO_J": ["RIDAGEYR", "SEQN"], "HSCRP_J": ["LBXHSCRP", "SEQN"], "RXQ_RX_J": ["RXDDRUG", "SEQN"],
    }
    assert all(len(item["xpt_sha256"]) == 64 for item in source["sources"])
    assert ctx.artifact_store.require(dataset.content["provenance"]["extraction_code_id"]).content["language"] == "python"
    assert len(ctx.artifact_store.list_artifacts(kind="dataset_quality_report")) == 1
    # Simulate a lost response after promotion, then restart from a checkpoint
    # that has only the approved plan and codebooks.
    snapshot = ctx.artifact_store.snapshot()
    snapshot["files"].pop(dataset.content["provenance"]["extraction_code_id"])
    snapshot["datasets"].pop(dataset.id)
    snapshot["dataset_persistence_attempts"].pop(dataset.id)
    for report in ctx.artifact_store.list_artifacts(kind="dataset_quality_report"):
        snapshot["files"].pop(report.id)
    ctx = replace(ctx, artifact_store=StateArtifactStore(snapshot))
    monkeypatch.setattr(provider, "run_session", lambda *_a, **_k: pytest.fail("retry reacquired participant files"))
    replay = invoke("nhanes-extract", **args)
    assert replay.artifacts[0].id == dataset.id
    assert len(ctx.artifact_store.list_artifacts(kind="dataset_quality_report")) == 1
    review(ctx, registry, "dbrag-request_dataset_review", {"dataset_id": dataset.id, "dataset_version": 1}, {"action": "approve"})
    assert ctx.artifact_store.require(dataset.id).status == "active"
    restored, dataframe = resolve_dataset(dataset_args, ctx, runtime_root=ctx.thread_storage)
    assert restored.id == dataset.id
    assert list(dataframe.columns) == list(expected.columns)


@pytest.fixture
def age_filter_scenario(tmp_path, monkeypatch):
    from epi_agent.nhanes_mcp import provider, workflow

    frame = pd.DataFrame({
        "SEQN": [105, 102, 101, 104, 103],
        "RIAGENDR": [1, 2, 1, 2, 2],
        "RIDAGEYR": [None, 20, 19, 80, 21],
        "RIDRETH3": [3, 4, 1, 6, 7],
    })
    studies = provider.bind_studies(StudyRegistry(), {
        "EPI_NHANES_MCP_ONLY": "1", "EPI_NHANES_MCP_CYCLES": CYCLE,
        "NHANES_MCP_CACHE": str(tmp_path / "cache"),
    })
    ctx = ToolContext(studies=studies, artifact_store=StateArtifactStore(), thread_id="thread", policy=None,
                      thread_storage=UserStorageLayout(tmp_path / "runtime").thread("owner", "thread"))
    registry = build_db_rag_tool_registry(studies=studies)
    book = ctx.artifact_store.save_artifact(
        kind="nhanes_codebook", status="active",
        content={"cycle": CYCLE, "table": "DEMO_J", "sha256": "a" * 64,
                 "fields": {name: {"label": name, "values": []} for name in frame}},
        provenance={"study_id": STUDY, "source_id": SOURCE, "thread_id": ctx.thread_id},
    )
    content = {
        "study_id": STUDY, "goal": "Extract participant IDs and original sex codes for adults age 20 and older",
        "required_fields": [field("DEMO_J", "SEQN")],
        "concepts": [{"concept_id": "sex", "label": "Sex", "fields": [field("DEMO_J", "RIAGENDR")]}],
    }
    exports = []
    executions = []

    def synthetic_export(source, calls, job):
        assert source.data_dir is None and source.source_id == SOURCE
        assert calls == [("export_source", {"table": "DEMO_J"})]
        manifest = json.loads((job / "approved.json").read_text())
        exports.append(manifest)
        columns = manifest["tables"]["DEMO_J"]["columns"]
        frame.loc[:, columns].to_parquet(job / "DEMO_J.parquet", index=False)
        return [{"cycle": CYCLE, "table": "DEMO_J", "columns": columns, "raw_rows": len(frame),
                 "parquet_sha256": __import__("hashlib").sha256((job / "DEMO_J.parquet").read_bytes()).hexdigest(),
                 "xpt_sha256": "b" * 64, "codebook_sha256": "a" * 64,
                 "acquisition": {"kind": "synthetic_fixture"}, "upstream": "synthetic_fixture"}]

    execute = workflow.preparation.execute
    def record_execution(program, job, exports):
        executions.append(program)
        return execute(program, job, exports)

    monkeypatch.setattr(provider, "run_session", synthetic_export)
    monkeypatch.setattr(workflow.preparation, "execute", record_execution)
    return ctx, registry, book, frame, content, exports, executions


@pytest.mark.parametrize("style", ["omitted", "explicit", "structured-reference", "canonical", "legacy-approved"])
def test_age_filter_handoff_keeps_age_out_of_reviewed_dataset(age_filter_scenario, style):
    from epi_agent.db_rag.tools import _canonical_content_sha256

    ctx, registry, book, frame, content, exports, executions = age_filter_scenario
    age = {"table": "DEMO_J", "column": "RIDAGEYR"}
    constraint = {**age, "operator": ">=", "value": 20}
    if style == "explicit":
        constraint["source"] = SOURCE
    eligibility = {"description": "Adults age 20 and older", "value_constraints": [constraint]}
    if style == "structured-reference":
        eligibility["referenced_columns"] = [age]
    if style == "canonical":
        eligibility = {"description": eligibility["description"], "predicate": '"DEMO_J"."RIDAGEYR" >= 20',
                       "referenced_columns": [field("DEMO_J", "RIDAGEYR")]}
    content["filters"] = [eligibility]
    if style == "legacy-approved":
        content["source_codebooks"] = {"DEMO_J": book.id}
        ref = ctx.artifact_store.save_dataset_plan(DatasetPlan.model_validate(content), status="approved")
        approved = ctx.artifact_store.require(ref)
    else:
        draft = registry.invoke("dbrag-save_dataset_plan", {"plan": content}, context=ctx).artifacts[0]
        registry.invoke("dbrag-validate_dataset_plan", {"plan_id": draft.id, "plan_version": draft.version}, context=ctx)
        shown, response = review(ctx, registry, "dbrag-request_dataset_plan_review",
                                 {"plan_id": draft.id, "version": draft.version},
                                 {"action": "approve", "selected_column_keys": [f"{SOURCE}::DEMO_J::RIAGENDR"]})
        shown_eligibility = shown["view"]["filters"][0]
        reviewed_refs = shown_eligibility.get("referenced_columns", []) + shown_eligibility.get("value_constraints", [])
        assert reviewed_refs and all((ref["source"], ref["table"], ref["column"]) ==
                                     (SOURCE, "DEMO_J", "RIDAGEYR") for ref in reviewed_refs)
        approved = ctx.artifact_store.require(response["refs"][0])
    assert approved.status == "approved"
    assert approved.content["filters"] == [eligibility]
    assert approved.content["source_codebooks"] == {"DEMO_J": book.id}
    before = approved.model_dump_json()
    approved_hash = _canonical_content_sha256(approved.content)
    assert not exports

    args = {"plan_id": approved.id, "plan_version": approved.version}
    result = registry.invoke("nhanes-extract", args, context=ctx)
    dataset = next(ctx.artifact_store.require(ref) for ref in result.artifacts if ref.kind == "subset")
    assert dataset.status == "pending_review"
    report = next(ctx.artifact_store.require(ref) for ref in result.artifacts if ref.kind == "dataset_quality_report")
    assert (report.content["dataset_id"], report.content["dataset_version"]) == (dataset.id, dataset.version)
    expected = frame.loc[frame.RIDAGEYR.ge(20), ["SEQN", "RIAGENDR"]].sort_values("SEQN").reset_index(drop=True)
    observed = pd.read_parquet(dataset.content["path"]).sort_values("SEQN").reset_index(drop=True)
    pd.testing.assert_frame_equal(observed, expected, check_dtype=False)
    assert dataset.content["columns"] == ["SEQN", "RIAGENDR"]
    assert Path(dataset.content["path"]).is_relative_to(ctx.thread_storage.root)
    manifest, = exports
    program, = executions
    assert manifest == {**args, "cycle": CYCLE, "tables": {
        "DEMO_J": {"columns": ["RIAGENDR", "RIDAGEYR", "SEQN"], "codebook_sha256": "a" * 64},
    }}
    assert sorted(program.references) == [(SOURCE, "DEMO_J", name) for name in manifest["tables"]["DEMO_J"]["columns"]]
    assert program.projection == ["SEQN", "RIAGENDR"]
    record = ctx.artifact_store.require(dataset.content["provenance"]["extraction_code_id"])
    resolved = record.content["row_filters"]["explicit_value"][0]
    for reference in resolved.get("referenced_columns", []) + resolved.get("value_constraints", []):
        assert reference["source"] == SOURCE
    receipt_path, = (ctx.thread_storage.root / "nhanes-jobs").glob("*.json")
    receipt = json.loads(receipt_path.read_text())
    assert receipt["plan_content_sha256"] == approved_hash
    assert ctx.artifact_store.require(approved.id).model_dump_json() == before

    if style == "legacy-approved":
        # Simulate the response being lost after persistence and before its
        # artifacts are available in the durable graph checkpoint.
        checkpoint = ctx.artifact_store.snapshot()
        for ref in result.artifacts:
            checkpoint["files"].pop(ref.id, None)
        checkpoint["datasets"].pop(dataset.id)
        checkpoint["dataset_persistence_attempts"].pop(dataset.id)
        resumed = replace(ctx, artifact_store=StateArtifactStore(checkpoint))
        replay = registry.invoke("nhanes-extract", args, context=resumed)
        assert replay.artifacts[0] == result.artifacts[0]
        assert resumed.artifact_store.require(dataset.id).content == dataset.content
        assert resumed.artifact_store.require(approved.id).model_dump_json() == before
        assert json.loads(receipt_path.read_text()) == receipt
        assert len(exports) == len(executions) == 1


@pytest.mark.parametrize(
    ("eligibility", "message"),
    [
        ({"value_constraints": [{**field("DEMO_J", "RIDAGEYR"), "source": "other", "operator": ">=", "value": 20}]},
         "outside the inspected cycle codebooks"),
        ({"predicate": "RIDAGEYR >= 20 AND RIDRETH3 = 3", "referenced_columns": [field("DEMO_J", "RIDAGEYR")]},
         "Ambiguous or undeclared canonical filter column"),
    ],
    ids=["invalid-source", "undeclared-predicate-input"],
)
def test_invalid_age_filters_cannot_acquire_data(age_filter_scenario, eligibility, message):
    ctx, registry, book, _, content, exports, _ = age_filter_scenario
    content.update(filters=[eligibility], source_codebooks={"DEMO_J": book.id})
    with pytest.raises(ToolExecutionError, match=message):
        registry.invoke("dbrag-save_dataset_plan", {"plan": content}, context=ctx)
    # An older approval still has to pass compiler checks on extraction.
    approved = ctx.artifact_store.save_dataset_plan(DatasetPlan.model_validate(content), status="approved")
    with pytest.raises(ToolExecutionError, match=message):
        registry.invoke("nhanes-extract", {"plan_id": approved.id, "plan_version": approved.version}, context=ctx)
    assert not exports


@pytest.mark.parametrize("duplicate_sex_field", [False, True], ids=["single-field", "duplicate-field-aliases"])
def test_filter_handoff_smoke_accepts_the_actual_projected_plan_review(age_filter_scenario, duplicate_sex_field):
    from api.schemas import DatasetPlanReviewInterrupt
    from scripts.review_continuation_smoke import review_goal_text
    from scripts.smoke_nhanes_filter_handoff_real import filter_source_references, stored_review_artifact, verify_plan
    from utils.review_interrupts import project_review_interrupt

    ctx, registry, _, _, content, _, _ = age_filter_scenario
    constraint = {"table": "DEMO_J", "column": "RIDAGEYR", "operator": ">=", "value": 20}
    content["filters"] = [{"description": "Adults age 20 and older", "value_constraints": [constraint]}]
    sex_alias = "RIAGENDR"
    if duplicate_sex_field:
        sex_alias = "original_sex_code"
        content["concepts"][0]["fields"][0]["output_column"] = sex_alias
        content["concepts"].append({"concept_id": "demographics", "label": "Demographics",
                                    "fields": [field("DEMO_J", "RIAGENDR", output_column="demographic_sex_code")]})
    draft = registry.invoke("dbrag-save_dataset_plan", {"plan": content}, context=ctx).artifacts[0]
    registry.invoke("dbrag-validate_dataset_plan", {"plan_id": draft.id, "plan_version": draft.version}, context=ctx)
    sex_key = f"{SOURCE}::DEMO_J::RIAGENDR"
    expected_aliases = {"SEQN": "SEQN", sex_alias: "RIAGENDR"}

    def check_interrupt(event):
        store = ctx.artifact_store
        payload = project_review_interrupt(event, {"artifacts": store.snapshot()})
        projected = DatasetPlanReviewInterrupt.model_validate(payload).model_dump(mode="json")
        stored = stored_review_artifact(store, projected)
        assert projected["artifact"]["expected_status"] == stored.status == "draft"
        goal = review_goal_text(projected, stored.model_dump(mode="json"))
        assert goal == content["goal"]
        assert projected["view"]["technical_details"] == (
            f'\nCDC NHANES {CYCLE} via Black Swan MCP. One row per participant. '
            'Include participants meeting "DEMO_J"."RIDAGEYR" >= 20.'
        )
        review_column, = [column for group in projected["view"]["concept_groups"] for column in group["columns"]]
        assert review_column["key"] == sex_key
        plan, aliases = verify_plan(store, stored, exact_projection=False)
        assert aliases == expected_aliases
        assert filter_source_references(plan) == [
            {"reference_type": "value_constraints", "source_form": "omitted", "reference": constraint},
        ]

    _, response = review(ctx, registry, "dbrag-request_dataset_plan_review", {"plan_id": draft.id, "version": draft.version},
                         {"action": "approve", "selected_column_keys": [sex_key]}, check_interrupt=check_interrupt)
    approved = ctx.artifact_store.require(response["refs"][0])
    assert approved.status == "approved"
    plan, aliases = verify_plan(ctx.artifact_store, approved, exact_projection=True)
    concept, = plan.concepts
    assert concept.concept_id == "sex"
    assert aliases == expected_aliases
