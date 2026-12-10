"""Independent participant reference across the approved extraction entry point."""
import hashlib
import json

import pandas as pd
import pytest

from epi_agent.artifacts import DatasetPlan, StateArtifactStore
from epi_agent.db_rag.tools import build_db_rag_tool_registry
from epi_agent.nhanes_mcp import provider, transform, workflow
from epi_agent.protocol import ToolContext
from epi_agent.studies import StudyRegistry
from utils.user_storage import UserStorageLayout


def context(root, cycles="2017-2018", owner="owner"):
    studies = provider.bind_studies(StudyRegistry(), {"EPI_NHANES_MCP_ONLY": "1", "EPI_NHANES_MCP_CYCLES": cycles,
                                                     "NHANES_MCP_CACHE": str(root / "cache")})
    return ToolContext(studies=studies, artifact_store=StateArtifactStore(), thread_id="thread", policy=None,
                       thread_storage=UserStorageLayout(root / "runtime").thread(owner, "thread"))


def exporter(frames, calls):
    def run(source, requests, job=None):
        results = []
        for name, arguments in requests:
            table = arguments.get("table")
            frame = frames[source.cycle, table]
            if name == "table_codebook":
                results.append({"cycle": source.cycle, "table": table, "sha256": "a" * 64,
                                "fields": {c: {"label": c, "values": []} for c in frame}})
            else:
                assert name == "export_source"
                manifest = json.loads((job / "approved.json").read_text())
                columns = manifest["tables"][table]["columns"]
                calls.append((source.cycle, table, columns))
                path = job / f"{table}.parquet"
                frame.loc[:, columns].to_parquet(path, index=False)
                results.append({"cycle": source.cycle, "table": table, "codebook_sha256": "a" * 64,
                                "xpt_sha256": "b" * 64, "columns": columns,
                                "parquet_sha256": hashlib.sha256(path.read_bytes()).hexdigest()})
        return results
    return run


@pytest.mark.parametrize("how", ["inner", "left"])
def test_new_extraction_executes_reviewed_python(tmp_path, monkeypatch, how):
    cycle = "2017-2018"
    study, source = "nhanes-" + cycle, "blackswan-" + cycle
    demo = pd.DataFrame({"SEQN": [1, 2, 3, 4, 5], "RIDAGEYR": [18, 20, 44, 56, None]})
    bmx = pd.DataFrame({"SEQN": [1, 2, 3], "BMXBMI": [20, 28, 30]})
    rx = pd.DataFrame({"SEQN": [1, 2, 2, 3], "DRUG": ["A", "B", "A", None]})
    frames = {(cycle, "DEMO_J"): demo, (cycle, "BMX_J"): bmx, (cycle, "RXQ_RX_J"): rx}
    ctx = context(tmp_path)
    registry = build_db_rag_tool_registry(studies=ctx.studies)
    invoke = lambda name, **args: registry.invoke(name, args, context=ctx)
    calls = []
    monkeypatch.setattr(provider, "run_session", exporter(frames, calls))
    def forbidden(*args, **kwargs):
        pytest.fail("SQL was invoked for a Python extraction")
    for module in (transform, workflow):
        monkeypatch.setattr(module, "compile_plan", forbidden, raising=False)
    monkeypatch.setattr(workflow, "execute_validated_extraction_sql", forbidden, raising=False)
    def ref(t, c):
        return dict(source=source, table=t, column=c)
    invoke("nhanes-codebooks", study_id=study, tables=[k[1] for k in frames])
    draft = invoke("dbrag-save_dataset_plan", plan=dict(study_id=study, goal="Adults with BMI and medication",
        required_fields=[ref("DEMO_J", "SEQN")], concepts=[dict(concept_id="bmi", label="BMI", fields=[ref("BMX_J", "BMXBMI")]),
        dict(concept_id="drug", label="Recorded A", fields=[dict(ref("RXQ_RX_J", "DRUG"), output_column="recorded")])],
        operations=[dict(source=source, name="join", left_table="DEMO_J", right_table=t, join_type=how,
                         key_pairs=[dict(left_column="SEQN", right_column="SEQN")]) for t in ("BMX_J", "RXQ_RX_J")],
        filters=[dict(value_constraints=[dict(ref("DEMO_J","RIDAGEYR"), operator=">=", value=20)])],
        reductions=[dict(source=source, table="RXQ_RX_J", group_by=[ref("RXQ_RX_J","SEQN")], strategy="any_match",
                         filters=[dict(value_constraints=[dict(ref("RXQ_RX_J","DRUG"),operator="=", value="A")])])])).artifacts[0]
    assert not calls
    approved = ctx.artifact_store.save_dataset_plan(DatasetPlan.model_validate(ctx.artifact_store.require(draft).content),
                                                    status="approved")
    result = invoke("nhanes-extract", plan_id=approved.id, plan_version=approved.version)
    dataset = ctx.artifact_store.require(result.artifacts[0])
    provenance = dataset.content["provenance"]
    extraction = ctx.artifact_store.require(provenance["extraction_code_id"])
    assert extraction.version == provenance["extraction_code_version"]
    assert extraction.kind == "extraction_code" and extraction.content["language"] == "python"
    assert hashlib.sha256(extraction.content["code"].encode()).hexdigest() == extraction.content["code_sha256"]
    assert dataset.status == "pending_review" and "sql" not in provenance and "sql_id" not in provenance
    assert not ctx.artifact_store.list_artifacts(kind="validated_sql")
    assert ctx.artifact_store.list_artifacts(kind="dataset_quality_report")[0].content["extraction_code_id"] == extraction.id
    observed = pd.read_parquet(dataset.content["path"])
    matched = pd.DataFrame({"SEQN": [1, 2, 3], "recorded": [1, 1, 0]})
    expected = demo.loc[demo.RIDAGEYR.ge(20), ["SEQN"]].merge(bmx, on="SEQN", how=how).merge(matched, on="SEQN", how=how)
    pd.testing.assert_frame_equal(observed.reset_index(drop=True), expected, check_dtype=False)



def test_two_owners_reuse_complete_xpts_and_recover_corrupt_cache(tmp_path, monkeypatch):
    """Exercise the real export/cache and Python worker with deterministic CDC transport."""
    from pathlib import Path
    import pyreadstat
    cache = tmp_path / "cache"
    monkeypatch.setenv("NHANES_MCP_CACHE",str(cache))
    from epi_agent.nhanes_mcp import server
    monkeypatch.setattr(server.catalog, "CACHE", cache)
    monkeypatch.setattr(server.catalog, "LOCAL_DATA", None)
    frames = {"DEMO_J":pd.DataFrame({"SEQN":[1.,2.,3.],"AGE":[19.,20.,44.],"SEX":[1.,2.,2.]}),
              "BMX_J":pd.DataFrame({"SEQN":[1.,2.,3.],"BMI":[18.,25.,22.]})}
    frames["DEMO_I"] = frames["DEMO_J"].copy()
    public = {}
    downloads = []
    for table, frame in frames.items():
        public[table+".htm"] = "".join(f"<dl><dt>Variable Name:</dt><dd>{col}</dd><dt>SAS Label:</dt><dd>{col}</dd></dl>"
                                         for col in frame).encode()
        path = tmp_path / (table + ".xpt")
        pyreadstat.write_xport(frame, path, file_format_version=5)
        public[path.name] = path.read_bytes()
    def get(urls):
        name = urls[0].split("/")[-1]
        downloads.append(name)
        return public[name], urls[0]
    monkeypatch.setattr(server.catalog,"_get",get)
    def local_mcp(source, requests, job=None):
        with monkeypatch.context() as env:
            if job:
                env.setenv("EPI_NHANES_JOB",str(job))
            return [getattr(server,name)(**args) for name,args in requests]
    monkeypatch.setattr(provider,"run_session",local_mcp)
    study, source = "nhanes-2017-2018", "blackswan-2017-2018"
    def extract(ctx, cut, field, table, release="2017-2018"):
        anchor = "DEMO_J" if release == "2017-2018" else "DEMO_I"
        study, source = "nhanes-" + release, "blackswan-" + release
        registry = build_db_rag_tool_registry(studies=ctx.studies)
        invoke = lambda name, **args: registry.invoke(name, args, context=ctx)
        ref = lambda t,c: {"source":source,"table":t,"column":c}
        tables = sorted({anchor,table})
        invoke("nhanes-codebooks", study_id=study, tables=tables)
        joins = [] if table == anchor else [dict(name="join",source=source,left_table=anchor,right_table=table,
                                                  key_pairs=[dict(left_column="SEQN",right_column="SEQN")],join_type="inner")]
        draft = invoke("dbrag-save_dataset_plan", plan=dict(study_id=study,goal="Review eligible participants",
            required_fields=[ref(anchor,"SEQN")], concepts=[dict(concept_id="field", label=field, fields=[ref(table,field)])],
            operations=joins, filters=[dict(value_constraints=[dict(ref(anchor,"AGE"),operator=">=",value=cut)])])).artifacts[0]
        assert not any(p.suffix == ".parquet" for p in cache.rglob("*"))
        approved = ctx.artifact_store.save_dataset_plan(DatasetPlan.model_validate(ctx.artifact_store.require(draft).content),status="approved")
        dataset = ctx.artifact_store.require(invoke("nhanes-extract",plan_id=approved.id,plan_version=approved.version).artifacts[0])
        expected = frames[anchor].loc[frames[anchor].AGE.ge(cut),["SEQN"]].merge(frames[table][["SEQN",field]],on="SEQN")
        pd.testing.assert_frame_equal(pd.read_parquet(dataset.content["path"]),expected,check_dtype=False)
        return dataset, approved
    alice, bob = context(tmp_path,owner="alice"), context(tmp_path,owner="bob")
    first, plan = extract(alice,20,"AGE","DEMO_J")
    extract(alice,40,"AGE","DEMO_J")
    second, _ = extract(bob,20,"SEX","DEMO_J")
    third, _ = extract(alice,20,"BMI","BMX_J")
    assert [name for name in downloads if name.endswith(".xpt")] == ["DEMO_J.xpt","BMX_J.xpt"]
    assert [s["acquisition"]["kind"] for s in second.content["provenance"]["nhanes_mcp"]["sources"]] == ["upstream_cache"]
    assert Path(first.content["path"]).is_relative_to(alice.thread_storage.root)
    assert Path(second.content["path"]).is_relative_to(bob.thread_storage.root)
    for artifact in (first.id,plan.id,first.content["provenance"]["extraction_code_id"]):
        with pytest.raises(KeyError):
            bob.artifact_store.require(artifact)
    (cache/"2017-2018"/"DEMO_J.xpt").write_bytes(b"interrupted download")
    extract(bob,19,"SEX","DEMO_J")
    extract(context(tmp_path, "2015-2016,2017-2018", owner="bob"), 19, "SEX", "DEMO_I", release="2015-2016")
    assert [name for name in downloads if name.endswith(".xpt")] == ["DEMO_J.xpt","BMX_J.xpt","DEMO_J.xpt","DEMO_I.xpt"]


@pytest.fixture
def native_semantic_revision(tmp_path, monkeypatch):
    from test_post_result_plan_revision import _record_user, _record_original_response, _review_dataset

    cycles = {"2015-2016": "DEMO_I", "2017-2018": "DEMO_J"}
    study, source, table = "nhanes-multi-cycle", "blackswan-multi-cycle", "demographics"
    ctx = _record_user(context(tmp_path, ",".join(cycles)), "b918941fac475a0e", "Extract ages")
    registry = build_db_rag_tool_registry(studies=ctx.studies)
    frames = {(cycle, physical): pd.DataFrame({"SEQN": [1, 2], "AGE": [18, 40]})
              for cycle, physical in cycles.items()}
    exports = []
    monkeypatch.setattr(provider, "run_session", exporter(frames, exports))
    for cycle, physical in cycles.items():
        registry.invoke("nhanes-codebooks", {"study_id": study, "cycle": cycle, "tables": [physical]}, context=ctx)
    field = lambda column: dict(source=source, table=table, column=column)
    raw = dict(study_id=study, goal="Ages", required_fields=[field("SEQN")],
               concepts=[dict(concept_id="age", label="Age", fields=[field("AGE")])],
               cycle_mappings=[dict(cycle=cycle, tables={table: dict(table=physical,
                   columns={"SEQN": "SEQN", "AGE": "AGE"}, compatibility="Age in years")})
                   for cycle, physical in cycles.items()])
    _, prior = _approve_native(ctx, registry, raw)
    # Record a completed prior turn as well so the current feedback must take
    # precedence over generic follow-up authorization for this approved plan.
    ctx = _record_original_response(ctx)
    turn_hash = "cb37a201edf18053"
    ctx = _record_user(ctx, turn_hash, "Prepare the approved cohort again.")
    previous = _extract_native(ctx, registry, prior)
    ctx = _review_dataset(ctx, registry, prior, previous,
                          {"action": "revise", "feedback": "Change eligibility to adults over 30."}, turn_hash=turn_hash)
    audit, = ctx.artifact_store.list_artifacts(kind="dataset_review_feedback")
    revised = {**raw, "filters": [dict(value_constraints=[dict(field("AGE"), operator=">", value=30)])]}
    return ctx, registry, prior, previous, audit, revised, exports


@pytest.mark.parametrize("with_controls", [False, True])
def test_current_python_review_rejects_source_free_same_study_plan(native_semantic_revision, with_controls):
    from dataclasses import replace
    from epi_agent.protocol import ToolExecutionError

    ctx, registry, prior, _, _, plan, _ = native_semantic_revision
    snapshot = ctx.artifact_store.snapshot()
    # Keep the authenticated current user and review decision, with no earlier follow-up authorization.
    snapshot["conversation_events"] = snapshot["conversation_events"][-2:]
    ctx = replace(ctx, artifact_store=StateArtifactStore(snapshot))
    candidate = {"study_id": plan["study_id"], "goal": "Revise eligibility", "concepts": []}
    controls = {"prior_id": prior.id, "prior_version": prior.version} if with_controls else {}
    with pytest.raises(ToolExecutionError) as invalid:
        registry.invoke("dbrag-save_dataset_plan", {"plan": candidate, **controls}, context=ctx)
    assert invalid.value.recoverable and invalid.value.code == "NHANES_PLAN_UNSUPPORTED"
    assert ctx.artifact_store.snapshot() == snapshot


def test_semantic_revision_keeps_previous_plan_and_cohort_until_approval(native_semantic_revision):
    from epi_agent.protocol import ToolExecutionError
    from test_nhanes_mcp_workflow import review

    ctx, registry, prior, previous, feedback, plan, exports = native_semantic_revision
    before, acquired = ctx.artifact_store.snapshot(), list(exports)
    with pytest.raises(ToolExecutionError) as missing:
        registry.invoke("dbrag-save_dataset_plan", {"plan": plan}, context=ctx)
    assert missing.value.code == "PLAN_REVISION_PREDECESSOR_REQUIRED" and missing.value.recoverable
    assert missing.value.details == {"prior_id": prior.id, "prior_version": prior.version}
    assert ctx.artifact_store.snapshot() == before and exports == acquired

    revised, = registry.invoke("dbrag-save_dataset_plan", {
        "plan": plan, "prior_id": prior.id, "prior_version": prior.version,
    }, context=ctx).artifacts
    draft = ctx.artifact_store.require(revised)
    assert draft.provenance["revision_of"] == {"id": prior.id, "kind": prior.kind, "version": prior.version}
    assert draft.provenance["nhanes_revision_feedback"] == {"id": feedback.id, "version": feedback.version}
    assert "revision_request" not in draft.provenance
    assert ctx.artifact_store.require(prior.id) == prior and ctx.artifact_store.require(previous.id) == previous
    assert exports == acquired
    _, decision = review(ctx, registry, "dbrag-request_dataset_plan_review",
                         {"plan_id": draft.id, "version": draft.version}, {"action": "approve"})
    approved = ctx.artifact_store.require(decision["refs"][0])
    replacement = _extract_native(ctx, registry, approved)
    assert ctx.artifact_store.require(previous.id).status == "pending_review"
    review(ctx, registry, "dbrag-request_dataset_review", {"dataset_id": replacement.id,
           "dataset_version": replacement.version}, {"action": "approve"})
    assert ctx.artifact_store.require(previous.id).status == "superseded"
    assert ctx.artifact_store.require(replacement.id).status == "active"
    assert ctx.artifact_store.require(prior.id) == prior


@pytest.mark.parametrize("damage", ["partial_event", "wrong_decision", "wrong_review_kind", "other_feedback",
                                    "feedback_dataset", "feedback_report", "plan_envelope"])
def test_invalid_current_native_review_ancestry_cannot_save_fresh_plan(native_semantic_revision, damage):
    from dataclasses import replace
    from epi_agent.protocol import ToolExecutionError

    ctx, registry, prior, _, feedback, plan, exports = native_semantic_revision
    snapshot = ctx.artifact_store.snapshot()
    decision = snapshot["conversation_events"][-1]
    identity = decision["dataset_revision"]
    if damage == "partial_event":
        del identity["plan_version"]
    elif damage == "other_feedback":
        identity["feedback_id"] = "different-feedback"
    elif damage == "wrong_decision":
        decision["decision"] = "approve"
    elif damage == "wrong_review_kind":
        decision["review_kind"] = "dataset_plan"
    elif damage in {"feedback_dataset", "feedback_report"}:
        key = "dataset" if damage == "feedback_dataset" else "quality_report"
        snapshot["files"][feedback.id]["content"]["provenance"][key]["id"] = "different-artifact"
    else:
        snapshot["files"][prior.id]["artifact_id"] = "different-plan"
    ctx = replace(ctx, artifact_store=StateArtifactStore(snapshot))
    acquired = list(exports)
    for predecessor in ({}, {"prior_id": prior.id, "prior_version": prior.version}):
        with pytest.raises(ToolExecutionError) as invalid:
            registry.invoke("dbrag-save_dataset_plan", {"plan": plan, **predecessor}, context=ctx)
        assert invalid.value.code == "PLAN_REVISION_REVIEW_INVALID" and invalid.value.recoverable
        assert ctx.artifact_store.snapshot() == snapshot and exports == acquired


@pytest.mark.parametrize("damage", [
    "report_envelope", "report_thread", "report_dataset", "report_plan", "report_execution", "report_sql",
    "report_content_dataset_version", "report_content_execution_version", "ambiguous_report",
    "feedback_dataset_version", "feedback_quality_report_version", "feedback_file_version",
    "ambiguous_feedback", "feedback_sql_version", "broken_pending_ancestor",
])
def test_restored_python_feedback_requires_exact_artifacts_and_scope(native_semantic_revision, damage):
    from dataclasses import replace
    from epi_agent.protocol import ToolExecutionError

    ctx, registry, prior, previous, feedback, plan, _ = native_semantic_revision
    snapshot = ctx.artifact_store.snapshot()
    report_id = feedback.content["quality_report_id"]
    report = snapshot["files"][report_id]
    audit = snapshot["files"][feedback.id]
    if damage == "report_envelope":
        report["artifact_id"] = "different-report"
    elif damage == "report_thread":
        report["content"]["provenance"]["thread_id"] = "different-thread"
    elif damage == "report_sql":
        report["content"]["provenance"]["sql"] = {"id": "other-execution", "version": 1}
    elif damage in {"report_dataset", "report_plan", "report_execution"}:
        name = {"report_dataset": "dataset", "report_plan": "plan", "report_execution": "extraction_code"}[damage]
        report["content"]["provenance"][name]["id"] = "different-artifact"
    elif damage.startswith("report_content_"):
        name = "dataset_version" if damage == "report_content_dataset_version" else "extraction_code_version"
        report["content"]["content"][name] = True
    elif damage in {"ambiguous_report", "ambiguous_feedback"}:
        artifact_id = report_id if damage == "ambiguous_report" else feedback.id
        snapshot["datasets"][artifact_id] = {"id": artifact_id}
    elif damage in {"feedback_dataset_version", "feedback_quality_report_version"}:
        name = "dataset" if damage == "feedback_dataset_version" else "quality_report"
        audit["content"]["provenance"][name]["version"] = True
    elif damage == "feedback_file_version":
        audit["version"] = True
    elif damage == "feedback_sql_version":
        audit["content"]["content"]["sql_version"] = None
    else:
        snapshot["datasets"][previous.id]["provenance"].update(
            predecessor_dataset_id="missing-ancestor", predecessor_dataset_version=1,
        )
    ctx = replace(ctx, artifact_store=StateArtifactStore(snapshot))
    with pytest.raises(ToolExecutionError) as invalid:
        registry.invoke("dbrag-save_dataset_plan", {"plan": plan, "prior_id": prior.id,
                        "prior_version": prior.version}, context=ctx)
    assert invalid.value.recoverable and invalid.value.code == "PLAN_REVISION_REVIEW_INVALID"
    assert ctx.artifact_store.snapshot() == snapshot


def test_repeated_native_review_uses_the_latest_dataset_and_feedback(native_semantic_revision):
    from epi_agent.protocol import ToolExecutionError
    from test_post_result_plan_revision import _review_dataset

    ctx, registry, prior, previous, first, plan, _ = native_semantic_revision
    args = {"plan": plan, "prior_id": prior.id, "prior_version": prior.version}
    stale, = registry.invoke("dbrag-save_dataset_plan", args, context=ctx).artifacts
    retry = registry.invoke("nhanes-extract", {"plan_id": prior.id, "plan_version": prior.version,
                            "predecessor_dataset_id": previous.id, "predecessor_dataset_version": previous.version},
                            context=ctx).artifacts[0]
    ctx = _review_dataset(ctx, registry, prior, retry, {"action": "revise", "feedback": first.content["feedback"]},
                          turn_hash="cb37a201edf18053")
    before = ctx.artifact_store.snapshot()
    with pytest.raises(ToolExecutionError, match="exact prior_id and prior_version"):
        registry.invoke("dbrag-save_dataset_plan", {**args, "prior_id": stale.id, "prior_version": stale.version}, context=ctx)
    assert ctx.artifact_store.snapshot() == before

    revised, = registry.invoke("dbrag-save_dataset_plan", args, context=ctx).artifacts
    draft = ctx.artifact_store.require(revised)
    exact = ctx.artifact_store.require(draft.provenance["nhanes_revision_feedback"]["id"])
    assert exact.id != first.id and exact.content["dataset_id"] == retry.id
    edited, = registry.invoke("dbrag-save_dataset_plan", {**args, "prior_id": draft.id, "prior_version": draft.version},
                              context=ctx).artifacts
    assert ctx.artifact_store.require(edited).provenance["nhanes_revision_feedback"] == draft.provenance["nhanes_revision_feedback"]


@pytest.mark.parametrize("indirect", [False, True])
def test_native_draft_with_matching_feedback_and_conflicting_plan_is_rejected(native_semantic_revision, indirect):
    from dataclasses import replace
    from epi_agent.protocol import ToolExecutionError

    ctx, registry, prior, _, _, plan, _ = native_semantic_revision
    args = {"plan": plan, "prior_id": prior.id, "prior_version": prior.version}
    original, = registry.invoke("dbrag-save_dataset_plan", args, context=ctx).artifacts
    edited = original
    if indirect:
        edited, = registry.invoke("dbrag-save_dataset_plan", {**args, "prior_id": original.id,
                                 "prior_version": original.version}, context=ctx).artifacts
    snapshot = ctx.artifact_store.snapshot()
    snapshot["files"][original.id]["content"]["provenance"]["revision_of"]["id"] = "other-approved-plan"
    ctx = replace(ctx, artifact_store=StateArtifactStore(snapshot))
    with pytest.raises(ToolExecutionError, match="exact prior_id and prior_version"):
        registry.invoke("dbrag-save_dataset_plan", {**args, "prior_id": edited.id,
                        "prior_version": edited.version}, context=ctx)
    assert ctx.artifact_store.snapshot() == snapshot


@pytest.mark.parametrize("current_single_feedback", [False, True])
def test_current_native_review_does_not_bind_another_study_or_a_new_turn(native_semantic_revision, current_single_feedback):
    from graph.conversation_events import build_assistant_event
    from test_post_result_plan_revision import _record_event, _record_user, _review_dataset

    ctx, registry, prior, _, _, pooled, _ = native_semantic_revision
    study, source = "nhanes-2017-2018", "blackswan-2017-2018"
    registry.invoke("nhanes-codebooks", {"study_id": study, "tables": ["DEMO_J"]}, context=ctx)
    single = dict(study_id=study, goal="Ages from the 2017-2018 release",
                  required_fields=[dict(source=source, table="DEMO_J", column="SEQN")],
                  concepts=[dict(concept_id="age", label="Age", fields=[dict(source=source, table="DEMO_J", column="AGE")])])
    changed, approved = _approve_native(ctx, registry, single)
    assert changed["artifact"]["version"] == 1
    assert "nhanes_revision_feedback" not in approved.provenance
    assert ctx.artifact_store.require(prior.id) == prior

    ctx = _record_event(ctx, build_assistant_event(actor="epi_agent", user_turn_hash="cb37a201edf18053",
                                                  text="The single-release plan is approved.", status="done"))
    ctx = _record_user(ctx, "eb083fb790a883de", "Expand the 2017-2018 plan to both releases.")
    if current_single_feedback:
        single_dataset = _extract_native(ctx, registry, approved)
        ctx = _review_dataset(ctx, registry, approved, single_dataset, {"action": "revise", "feedback": "Use both releases."},
                              turn_hash="eb083fb790a883de")
    historical = ctx.artifact_store.snapshot()
    _, expanded = _approve_native(ctx, registry, pooled, prior_id=approved.id, prior_version=approved.version)
    result = _extract_native(ctx, registry, expanded)
    assert result.status == "pending_review" and result.provenance["study_id"] == pooled["study_id"]
    rows = pd.read_parquet(result.content["path"])
    assert set(rows["CYCLE"]) == {"2015-2016", "2017-2018"}
    draft = ctx.artifact_store.require(expanded.provenance["supersedes"])
    assert draft.provenance["revision_request"]["user_turn_hash"] == "eb083fb790a883de"
    assert draft.provenance["revision_of"] == {"id": approved.id, "version": approved.version, "kind": approved.kind}
    assert "nhanes_revision_feedback" not in expanded.provenance
    assert "predecessor_dataset_id" not in result.provenance
    saved = ctx.artifact_store.snapshot()
    for collection in ("files", "datasets"):
        assert all(saved[collection][key] == value for key, value in historical[collection].items())
    fresh, = registry.invoke("dbrag-save_dataset_plan", {"plan": pooled}, context=ctx).artifacts
    assert fresh.version == 1 and "revision_of" not in ctx.artifact_store.require(fresh).provenance


@pytest.mark.parametrize("disk_receipt",[True,False])
def test_historical_sql_replays_without_python_or_acquisition(tmp_path, monkeypatch, disk_receipt):
    import duckdb
    from epi_agent.db_rag import tools as db
    from db_rag.service.sql_service import validate_extraction_sql, execute_validated_extraction_sql
    from test_nhanes_mcp_workflow import field
    ctx = context(tmp_path)
    frame = pd.DataFrame({"SEQN":[1,2],"AGE":[19,24]})
    cycle, table = "2017-2018", "DEMO_J"
    source = provider.source_for(ctx.studies.require("nhanes-"+cycle))
    books = {table:{"cycle":cycle,"table":table,"fields":{c:{"label":c,"values":[]} for c in frame},"sha256":"a"*64}}
    book = ctx.artifact_store.save_artifact(kind="nhanes_codebook",content=books[table],provenance={"study_id":"nhanes-"+cycle})
    plan = DatasetPlan(study_id="nhanes-"+cycle,goal="Legacy ages",source_codebooks={table:book.id},required_fields=[field(table,"SEQN")],
                       concepts=[dict(concept_id="age",label="Age",fields=[field(table,"AGE")])])
    stored = ctx.artifact_store.require(ctx.artifact_store.save_dataset_plan(plan,status="approved"))
    sql,needed,derived = transform.compile_plan(plan,source.source_id,books)
    database = tmp_path / "historical.duckdb"
    with duckdb.connect(str(database)) as conn:
        conn.register("frame",frame)
        conn.execute("create table DEMO_J as select * from frame")
    columns = db._plan_columns(plan)
    validated = validate_extraction_sql(sql=sql,approved_tables=[table],approved_columns=columns,approved_output_columns=columns,database_path=database)
    result = execute_validated_extraction_sql(validated,source_tables=[table],database_path=database)
    sql_art = db._validated_sql_artifact(ctx,plan_id=stored.id,plan_version=1,plan=plan,validated=validated,
                                         origin="nhanes_mcp_reviewed_plan",tables=[table],columns=columns,source_run={"codebooks":plan.source_codebooks})
    args = dict(plan_id=stored.id,plan_version=1)
    fresh = db._persist_extraction_result(args,ctx,stored_plan=stored,plan=plan,sql_artifact=sql_art,
        validated=validated,execution=result,source_catalog=workflow.schema_catalog(source,books,derived))
    assert fresh.message.startswith("Executed validated SQL dataset_id=")
    dataset = fresh.artifacts[0]
    if disk_receipt:
        folder = ctx.thread_storage.root / "nhanes-jobs"
        folder.mkdir()
        key = hashlib.sha256(json.dumps([stored.id,1,None,None]).encode()).hexdigest()
        (folder/(key+".json")).write_text(json.dumps(dict(plan_content_sha256=db._canonical_content_sha256(stored.content),
                                                         artifact=ctx.artifact_store.snapshot()["files"][sql_art.id])))
    monkeypatch.setattr(provider, "run_session", lambda *a, **k: pytest.fail("legacy replay reacquired source"))
    replay = provider.extract(args,ctx)
    assert replay.artifacts[0] == dataset
    assert replay.message.startswith("Reused validated SQL dataset_id=")
    assert ctx.artifact_store.require(dataset).provenance["sql_id"] == sql_art.id
    assert not ctx.artifact_store.list_artifacts(kind="extraction_code")
    # Earlier SQL replacements settled their own ancestry. Python approval stops
    # at this SQL subset even when an older SQL parent is no longer available.
    saved = ctx.artifact_store.snapshot()
    saved["datasets"][dataset.id]["provenance"].update(predecessor_dataset_id="previous-sql", predecessor_dataset_version=1)
    restored = StateArtifactStore(saved)
    lineage = dict(args, thread_id=ctx.thread_id, study_id=plan.study_id,
                   predecessor_dataset_id=dataset.id, predecessor_dataset_version=dataset.version)
    assert restored.nhanes_pending_ancestors(lineage) == (dataset,)
    assert restored.snapshot() == saved

    # A fresh, reviewed retry of a genuine historical SQL subset can use Python.
    from test_nhanes_mcp_workflow import review
    registry = build_db_rag_tool_registry(studies=ctx.studies)
    review(ctx, registry, "dbrag-request_dataset_review", {"dataset_id": dataset.id, "dataset_version": dataset.version},
           {"action": "revise", "feedback": "Prepare this same approved cohort again."})
    calls = []
    monkeypatch.setattr(provider, "run_session", exporter({(cycle, table): frame}, calls))
    retry = registry.invoke("nhanes-extract", {**args, "predecessor_dataset_id": dataset.id,
                            "predecessor_dataset_version": dataset.version}, context=ctx)
    assert retry.message.startswith("Executed Python preparation ") and len(calls) == 1
    child = retry.artifacts[0]
    review(ctx, registry, "dbrag-request_dataset_review", {"dataset_id": child.id, "dataset_version": child.version},
           {"action": "approve"})
    assert ctx.artifact_store.require(child).status == "active"
    assert ctx.artifact_store.require(dataset).status == "superseded"


@pytest.mark.parametrize("problem", ["missing-file","changed-input","duplicate-id","wrong-thread","wrong-owner","bad-code-hash"])
def test_job_rejects_invalid_evidence(tmp_path, monkeypatch, problem):
    from dataclasses import replace
    from epi_agent.protocol import ToolExecutionError

    ctx = context(tmp_path)
    registry = build_db_rag_tool_registry(studies=ctx.studies)
    invoke = lambda name, **args: registry.invoke(name, args, context=ctx)
    cycle, table = "2017-2018", "DEMO_J"
    study, source = "nhanes-"+cycle, "blackswan-"+cycle
    frame = pd.DataFrame({"SEQN":[1,1 if problem=="duplicate-id" else 2], "AGE":[19,21]})
    actual_export = exporter({(cycle,table):frame}, [])
    def export(source, requests, job=None):
        rows = actual_export(source, requests, job)
        if job and problem == "missing-file":
            return []
        if job and problem == "changed-input":
            (job/(table+".parquet")).write_bytes(b"changed after export")
        return rows
    monkeypatch.setattr(provider,"run_session",export)
    book = invoke("nhanes-codebooks", study_id=study, tables=[table]).artifacts[0]
    field = lambda c: dict(table=table,source=source,column=c)
    plan = DatasetPlan(study_id=study,goal="Age",source_codebooks={table:book.id},
        required_fields=[field("SEQN")],concepts=[dict(concept_id="age",label="Age",fields=[field("AGE")])])
    approved = ctx.artifact_store.save_dataset_plan(plan,status="approved",provenance={"thread_id":ctx.thread_id})
    args = dict(plan_id=approved.id,plan_version=1)
    if problem == "wrong-thread":
        ctx = replace(ctx,thread_id="other")
    if problem == "wrong-owner":
        ctx = replace(ctx,thread_storage=UserStorageLayout(tmp_path / "runtime").thread("bob",ctx.thread_id))
    if problem == "bad-code-hash":
        invoke("nhanes-extract",**args)
        receipt, = (ctx.thread_storage.root/"nhanes-jobs").glob("*.json")
        payload = json.loads(receipt.read_text())
        payload["artifact"]["content"]["content"]["code_sha256"] = "c"*64
        receipt.write_text(json.dumps(payload))
    with pytest.raises((ValueError, ToolExecutionError), match="missing|hash|unique|thread|owner|receipt"):
        invoke("nhanes-extract",**args)
    assert len(ctx.artifact_store.list_artifacts(kind="subset")) == int(problem=="bad-code-hash")


def test_null_sensitive_python_filters_and_aggregates(tmp_path, monkeypatch):
    cycle, table = "2017-2018","DEMO_J"
    study, source = "nhanes-"+cycle,"blackswan-"+cycle
    ctx = context(tmp_path)
    invoke = lambda name, **args: build_db_rag_tool_registry(studies=ctx.studies).invoke(name,args,context=ctx)
    demo = pd.DataFrame({"SEQN":[1,2,3,4,5,6],"AGE":[20,23,None,41,64,None],"TYPE":[1,2,2,1,3,None]})
    labs = pd.DataFrame({"SEQN":[1,1,2,2,3,3,4],"READING":[None,None,3.,5.,2.,6.,7.]})
    monkeypatch.setattr(provider,"run_session", exporter({(cycle,table):demo,(cycle,"LAB_J"):labs},[]))
    def f(t,c):
        return dict(source=source,table=t,column=c)
    books = invoke("nhanes-codebooks",study_id=study,tables=[table,"LAB_J"]).artifacts
    plan = DatasetPlan(study_id=study,goal="Reviewed eligibility and summed readings",
        source_codebooks={ctx.artifact_store.require(b).content["table"]:b.id for b in books},required_fields=[f(table,"SEQN")],
        concepts=[dict(concept_id="reading",label="Reading sum",fields=[dict(f("LAB_J","READING"),output_column="total")])],
        operations=[dict(name="join",source=source,left_table=table,right_table="LAB_J",join_type="left",
                         key_pairs=[dict(left_column="SEQN", right_column="SEQN")])],
        filters=[dict(predicate="(AGE BETWEEN 20 AND 30 AND TYPE NOT IN (3)) OR (AGE IS NULL AND TYPE = 2)",
                      referenced_columns=[f(table,"AGE"), f(table,"TYPE")])],
        reductions=[dict(source=source,table="LAB_J",strategy="aggregate",group_by=[f("LAB_J","SEQN")],
                         aggregates=[dict(function="sum",field=f("LAB_J","READING"))])])
    ref = ctx.artifact_store.save_dataset_plan(plan,status="approved")
    dataset = ctx.artifact_store.require(invoke("nhanes-extract",plan_id=ref.id,plan_version=ref.version).artifacts[0])
    pd.testing.assert_frame_equal(pd.read_parquet(dataset.content["path"]),pd.DataFrame({"SEQN":[1,2,3],"total":[None,8.,8.]}))



def test_graph_execution_reference_recovers_without_sidecar(tmp_path, monkeypatch):
    cycle, table = "2017-2018","DEMO_J"
    study, source = "nhanes-"+cycle,"blackswan-"+cycle
    ctx = context(tmp_path)
    invoke = lambda name, **args: build_db_rag_tool_registry(studies=ctx.studies).invoke(name,args,context=ctx)
    monkeypatch.setattr(provider,"run_session",exporter({(cycle,table):pd.DataFrame({"SEQN":[1],"AGE":[30]})},[]))
    book = invoke("nhanes-codebooks",study_id=study,tables=[table]).artifacts[0]
    field = lambda c: dict(source=source,table=table,column=c)
    ref = ctx.artifact_store.save_dataset_plan(DatasetPlan(study_id=study,goal="Age",source_codebooks={table:book.id},
        required_fields=[field("SEQN")],concepts=[dict(concept_id="age",label="Age",fields=[field("AGE")])]),status="approved")
    args = dict(plan_id=ref.id,plan_version=ref.version)
    original = invoke("nhanes-extract",**args)
    sidecar, = (ctx.thread_storage.root/"nhanes-jobs").glob("*.json")
    sidecar.unlink()
    monkeypatch.setattr(provider,"run_session",lambda *a,**k:pytest.fail("repeat acquired participant data"))
    replay = invoke("nhanes-extract",**args)
    assert replay.artifacts == original.artifacts
    assert original.message.startswith("Executed Python preparation dataset_id=")
    assert replay.message.startswith("Reused Python preparation dataset_id=")


def _review_fixture(tmp_path, monkeypatch, frames, *, value_codes=None):
    from test_nhanes_mcp_workflow import CYCLE, STUDY

    ctx = context(tmp_path)
    registry = build_db_rag_tool_registry(studies=ctx.studies)
    calls = []
    export = exporter({(CYCLE, table): frame for table, frame in frames.items()}, calls)

    def mcp(source, requests, job=None):
        rows = export(source, requests, job)
        if job is None:
            for book in rows:
                for column, codes in (value_codes or {}).get(book["table"], {}).items():
                    book["fields"][column]["values"] = [{"code": code, "description": code} for code in codes]
        return rows

    monkeypatch.setattr(provider, "run_session", mcp)
    books = registry.invoke("nhanes-codebooks", {"study_id": STUDY, "tables": list(frames)}, context=ctx)
    return ctx, registry, calls, {ctx.artifact_store.require(b).content["table"]: b.id for b in books.artifacts}


def _approve_native(ctx, registry, plan, **save_args):
    from test_nhanes_mcp_workflow import review

    draft = registry.invoke("dbrag-save_dataset_plan", {"plan": plan, **save_args}, context=ctx).artifacts[0]
    registry.invoke("dbrag-validate_dataset_plan", {"plan_id": draft.id, "plan_version": draft.version}, context=ctx)
    shown, decision = review(ctx, registry, "dbrag-request_dataset_plan_review",
                             {"plan_id": draft.id, "version": draft.version}, {"action": "approve"})
    return shown, ctx.artifact_store.require(decision["refs"][0])


def _extract_native(ctx, registry, plan):
    result = registry.invoke("nhanes-extract", {"plan_id": plan.id, "plan_version": plan.version}, context=ctx)
    return ctx.artifact_store.require(result.artifacts[0])


def _review_plan(fields, **settings):
    from test_nhanes_mcp_workflow import STUDY, field

    return dict(study_id=STUDY, goal="Review participant eligibility", required_fields=[field("DEMO_J", "SEQN")],
                concepts=[dict(concept_id="requested", label="Requested variables", fields=fields)], **settings)


@pytest.mark.parametrize("existing_approved", [False, True])
def test_review_key_any_match_cannot_overwrite_participants(tmp_path, monkeypatch, existing_approved):
    from epi_agent.protocol import ToolExecutionError
    from test_nhanes_mcp_workflow import SOURCE, field

    demo = pd.DataFrame({"SEQN": [1, 2, 3], "AGE": [21, 32, 43]})
    rx = pd.DataFrame({"SEQN": [2, 2, 3]})
    ctx, registry, calls, books = _review_fixture(tmp_path, monkeypatch, {"DEMO_J": demo, "RX_J": rx})
    rx_id = field("RX_J", "SEQN")
    plan = _review_plan([field("DEMO_J", "AGE")],
        operations=[dict(name="join", source=SOURCE, left_table="DEMO_J", right_table="RX_J", join_type="inner",
                         key_pairs=[dict(left_column="SEQN", right_column="SEQN")])],
        reductions=[dict(source=SOURCE, table="RX_J", strategy="any_match", group_by=[rx_id],
                         filters=[dict(value_constraints=[dict(rx_id, operator="IS NOT NULL")])])])
    with pytest.raises(ToolExecutionError, match="any_match.*SEQN"):
        if existing_approved:
            approved = ctx.artifact_store.save_dataset_plan(DatasetPlan(**plan, source_codebooks=books), status="approved")
            _extract_native(ctx, registry, approved)
        else:
            _approve_native(ctx, registry, plan)
    assert calls == []
    assert not ctx.artifact_store.list_artifacts(kind="subset")


@pytest.mark.parametrize(("column", "condition", "expected_ids"), [
    ("CAT", {"operator": "=", "value": "1"}, [1]),
    ("CAT", {"operator": "NOT IN", "values": ["1", "2"]}, [4]),
    ("CAT", {"operator": "<=", "value": "2"}, [1, 2]),
    ("CAT", "CAT = '1'", [1]),
    ("CAT", "CAT BETWEEN '2' AND '10'", [2, 4]),
    ("CAT", "NOT (CAT IN ('2', '10'))", [1]),
    ("TXT", "TXT IN ('01', '10')", [1, 4]),
    ("TXT", "TXT BETWEEN '01' AND '1'", [1, 2]),
])
def test_review_literals_follow_physical_type(tmp_path, monkeypatch, column, condition, expected_ids):
    from test_nhanes_mcp_workflow import field

    table = "DEMO_J"
    demo = pd.DataFrame({"SEQN": [1, 2, 3, 4], "CAT": [1., 2., None, 10.], "TXT": ["01", "1", None, "10"]})
    codes = {table: {"CAT": ["1", "2", "10"], "TXT": ["01", "1", "10"]}}
    ctx, registry, _, _ = _review_fixture(tmp_path, monkeypatch, {table: demo}, value_codes=codes)
    ref = field(table, column)
    row_filter = (dict(predicate=condition, referenced_columns=[ref]) if isinstance(condition, str)
                  else dict(value_constraints=[dict(ref, **condition)]))
    _, plan = _approve_native(ctx, registry, _review_plan([ref], filters=[row_filter]))
    dataset = _extract_native(ctx, registry, plan)
    expected = demo.loc[demo.SEQN.isin(expected_ids), ["SEQN", column]].reset_index(drop=True)
    pd.testing.assert_frame_equal(pd.read_parquet(dataset.content["path"]), expected)


@pytest.mark.parametrize("implicit_source", [False, True])
def test_review_canonical_cohort_and_reduction(tmp_path, monkeypatch, implicit_source):
    from test_nhanes_mcp_workflow import SOURCE, field

    demo = pd.DataFrame({"SEQN": [1, 2, 3, 4, 5], "AGE": [12, 22, 24, 25, 42]})
    rx = pd.DataFrame({"SEQN": [2, 2, 3, 5], "CAT": [None, 2., None, 1.]})
    ctx, registry, _, _ = _review_fixture(tmp_path, monkeypatch, {"DEMO_J": demo, "RX_J": rx})
    def canonical(table, col, predicate):
        ref = {"table": table, "column": col} if implicit_source else field(table, col)
        return dict(predicate=predicate, referenced_columns=[ref])

    cutoff = canonical("DEMO_J", "AGE", "AGE >= 20")
    match = canonical("RX_J", "CAT", "CAT IN ('2')")
    raw = _review_plan([dict(field("RX_J", "CAT"), output_column="recorded")], filters=[cutoff],
        operations=[dict(name="join", source=SOURCE, left_table="DEMO_J", right_table="RX_J", join_type="left",
                         key_pairs=[dict(left_column="SEQN", right_column="SEQN")])],
        reductions=[dict(source=SOURCE, table="RX_J", strategy="any_match", group_by=[field("RX_J", "SEQN")],
                         filters=[match])])
    shown, plan = _approve_native(ctx, registry, raw)
    assert all(name in shown["view"]["technical_details"] for name in ("AGE", "CAT", "20", "'2'"))
    result = _extract_native(ctx, registry, plan)
    expected = pd.DataFrame({"SEQN": [2, 3, 4, 5], "recorded": [1., 0., None, 0.]})
    pd.testing.assert_frame_equal(pd.read_parquet(result.content["path"]), expected)


def test_review_sum_requires_numeric_measurements_before_persistence(tmp_path, monkeypatch):
    from epi_agent.protocol import ToolExecutionError
    from test_nhanes_mcp_workflow import SOURCE, field

    demo = pd.DataFrame({"SEQN": [1, 1, 2], "TXT": ["a", "b", "c"]})
    ctx, registry, _, _ = _review_fixture(tmp_path, monkeypatch, {"DEMO_J": demo})
    txt = field("DEMO_J", "TXT")
    raw = _review_plan([txt], reductions=[dict(source=SOURCE, table="DEMO_J", strategy="aggregate",
        group_by=[field("DEMO_J", "SEQN")], aggregates=[dict(function="sum", field=txt)])])
    _, plan = _approve_native(ctx, registry, raw)
    with pytest.raises(ToolExecutionError, match="sum.*DEMO_J.TXT.*numeric"):
        _extract_native(ctx, registry, plan)
    assert not ctx.artifact_store.list_artifacts(kind="subset")
    assert not ctx.artifact_store.list_artifacts(kind="extraction_code")


@pytest.mark.parametrize("same_plan_retry", [False, True])
def test_review_approval_settles_all_rejected_pending_ancestors(tmp_path, monkeypatch, same_plan_retry):
    from dataclasses import replace
    from epi_agent.protocol import ToolExecutionError
    from test_nhanes_mcp_workflow import field, review
    from test_post_result_plan_revision import _record_user, _record_event, build_review_decision_event

    demo = pd.DataFrame({"SEQN": [1, 2, 3], "AGE": [25, 35, 45]})
    ctx, registry, _, _ = _review_fixture(tmp_path, monkeypatch, {"DEMO_J": demo})
    turn = "b918941fac475a0e"
    ctx = _record_user(ctx, turn, "Extract ages")
    age = field("DEMO_J", "AGE")
    def prepare(cut, **save_args):
        goal = _review_plan([age], filters=[dict(value_constraints=[dict(age, operator=">=", value=cut)])])
        _, plan = _approve_native(ctx, registry, goal, **save_args)
        if save_args and cut == 40:
            # Restored semantic plan, no explicit predecessor. Its saved feedback
            # resolves the previous dataset, whose own grandparent is now stale.
            damaged = ctx.artifact_store.snapshot()
            damaged["datasets"][first.id]["version"] += 1
            stale = replace(ctx, artifact_store=StateArtifactStore(damaged))
            paths = set(tmp_path.rglob("*"))
            with monkeypatch.context() as guard:
                guard.setattr(workflow, "dataset_persistence_lock", lambda **kw: pytest.fail("semantic ancestry opened lock"))
                with pytest.raises(ToolExecutionError) as error:
                    _extract_native(stale, registry, plan)
            assert error.value.code == "PREDECESSOR_LINEAGE_MISMATCH"
            assert stale.artifact_store.snapshot() == damaged and set(tmp_path.rglob("*")) == paths
        dataset = _extract_native(ctx, registry, plan)
        assert pd.read_parquet(dataset.content["path"]).SEQN.tolist() == list(demo.loc[demo.AGE >= cut, "SEQN"])
        return plan, dataset

    def decide(current_context, ds, **decision):
        return review(current_context, registry, "dbrag-request_dataset_review",
                      {"dataset_id": ds.id, "dataset_version": ds.version}, decision)

    _, unrelated = prepare(18)
    plan, first = prepare(20)
    ancestors = []
    child = first
    for cut in (30, 40):
        message = f"Include adults aged {cut} and older."
        decide(ctx, child, action="revise", feedback=message)
        ancestors.append(child)
        ctx = _record_event(ctx, build_review_decision_event(actor="human", user_turn_hash=turn, review_kind="dataset",
                                                              decision="revise", text=message))
        plan, child = prepare(cut, prior_id=plan.id, prior_version=plan.version)
    if same_plan_retry:
        decide(ctx, child, action="revise", feedback="Prepare the same approved cohort again.")
        ancestors.append(child)
        result = registry.invoke("nhanes-extract", {
            "plan_id": plan.id, "plan_version": plan.version,
            "predecessor_dataset_id": child.id, "predecessor_dataset_version": child.version,
        }, context=ctx)
        child = ctx.artifact_store.require(result.artifacts[0])

    def statuses(context):
        return [context.artifact_store.require(ds.id).status for ds in [*ancestors, child, unrelated]]

    pending = ["pending_review"] * (len(ancestors) + 2)
    assert statuses(ctx) == pending
    before_walk = ctx.artifact_store.snapshot()
    path = ctx.artifact_store.nhanes_pending_ancestors(child.provenance)
    assert [ref.id for ref in path] == [item.id for item in reversed(ancestors)]
    assert ctx.artifact_store.snapshot() == before_walk
    # A stale reference or cross-thread grandparent must roll back the whole approval.
    for corruption in ("thread", "version"):
        damaged = ctx.artifact_store.snapshot()
        first_record = damaged["datasets"][first.id]
        if corruption == "thread":
            first_record["provenance"]["thread_id"] = "other"
        else:
            first_record["version"] += 1
        copy = replace(ctx, artifact_store=StateArtifactStore(damaged))
        with pytest.raises(ToolExecutionError):
            decide(copy, child, action="approve")
        assert statuses(copy) == pending
        assert copy.artifact_store.snapshot().get("active_dataset_id") is None
    decide(ctx, child, action="approve")
    assert statuses(ctx) == ["superseded"] * len(ancestors) + ["active", "pending_review"]
    for ancestor in ancestors:
        with pytest.raises(ToolExecutionError, match="superseded"):
            decide(ctx, ancestor, action="approve")
    assert ctx.artifact_store.snapshot()["active_dataset_id"] == child.id
    monkeypatch.setattr(provider, "run_session", lambda *_args, **_kwargs: pytest.fail("approved replay reacquired inputs"))
    args = {"plan_id": plan.id, "plan_version": plan.version}
    if same_plan_retry:
        args.update(predecessor_dataset_id=ancestors[-1].id, predecessor_dataset_version=ancestors[-1].version)
    replay = registry.invoke("nhanes-extract", args, context=ctx)
    assert replay.artifacts[0].id == child.id and replay.message.startswith("Reused Python preparation ")


@pytest.mark.parametrize(("column", "literal", "message"), [("TXT", 1, "character"), ("CAT", "unknown", "numeric")])
def test_review_incompatible_literal_fails_before_persistence(tmp_path, monkeypatch, column, literal, message):
    from epi_agent.protocol import ToolExecutionError
    from test_nhanes_mcp_workflow import field

    table = "DEMO_J"
    frame = pd.DataFrame({"SEQN": [1, 2], "TXT": ["01", "1"], "CAT": [1., None]})
    ctx, registry, _, _ = _review_fixture(tmp_path, monkeypatch, {table: frame})
    ref = field(table, column)
    _, plan = _approve_native(ctx, registry, _review_plan([ref], filters=[
        dict(value_constraints=[dict(ref, operator="IN", values=[literal])])
    ]))
    with pytest.raises(ToolExecutionError, match=message):
        _extract_native(ctx, registry, plan)
    assert not ctx.artifact_store.list_artifacts(kind="subset")


def test_review_quoted_decimal_keeps_measurement_precision(tmp_path, monkeypatch):
    from test_nhanes_mcp_workflow import field

    ref = field("DEMO_J", "VALUE")
    table = pd.DataFrame({"SEQN": [1, 2], "VALUE": [0., 1e-19]})
    ctx, registry, _, _ = _review_fixture(tmp_path, monkeypatch, {"DEMO_J": table})
    condition = dict(value_constraints=[dict(ref, operator="=", value="0.0000000000000000001")])
    _, plan = _approve_native(ctx, registry, _review_plan([ref], filters=[condition]))
    dataset = _extract_native(ctx, registry, plan)
    pd.testing.assert_frame_equal(pd.read_parquet(dataset.content["path"]), table.iloc[[1]].reset_index(drop=True))


def test_nhanes_replays_normalized_family_after_sidecar_loss(tmp_path, monkeypatch):
    from dataclasses import replace
    from epi_agent.db_rag import tools as db
    from test_nhanes_mcp_workflow import field, review

    ctx, registry, exports, _ = _review_fixture(tmp_path, monkeypatch, {"DEMO_J": pd.DataFrame({"SEQN": [1], "AGE": [40]})})
    _, stored = _approve_native(ctx, registry, _review_plan([field("DEMO_J", "AGE")]))
    first = _extract_native(ctx, registry, stored)
    review(ctx, registry, "dbrag-request_dataset_review", {"dataset_id": first.id, "dataset_version": first.version},
           {"action": "revise", "feedback": "Prepare this same cohort again."})
    args = {"plan_id": stored.id, "plan_version": stored.version, "predecessor_dataset_id": first.id,
            "predecessor_dataset_version": first.version}
    replacement = registry.invoke("nhanes-extract", args, context=ctx)
    dataset = ctx.artifact_store.require(replacement.artifacts[0])
    code = ctx.artifact_store.require(dataset.provenance["extraction_code_id"])
    plan = DatasetPlan.model_validate(stored.content)
    source = provider.source_for(ctx.studies.require(plan.study_id))
    _, books = workflow.bind_codebooks(plan, ctx, source)
    frame = pd.read_parquet(dataset.content["path"])
    feedback, = ctx.artifact_store.list_artifacts(kind="dataset_review_feedback")
    snapshot = ctx.artifact_store.snapshot()
    del snapshot["files"][feedback.id]
    ctx = replace(ctx, artifact_store=StateArtifactStore(snapshot))
    # The exact committed family can be inspected but cannot authorize fresh worker output.
    from epi_agent.protocol import ToolExecutionError
    before_exports = list(exports)
    with monkeypatch.context() as guard:
        guard.setattr(workflow, "TemporaryDirectory", lambda **kwargs: pytest.fail("damaged replay started a job"))
        with pytest.raises(ToolExecutionError) as error:
            registry.invoke("nhanes-extract", args, context=ctx)
    assert error.value.code == "PREDECESSOR_FEEDBACK_REQUIRED"
    assert ctx.artifact_store.snapshot() == snapshot and exports == before_exports
    # Persist an ordinary recovery using the shared persistence boundary and the
    # exact original execution, the same transition supported for historical SQL.
    normalized = db._persist_extraction_result(args, ctx, stored_plan=stored, plan=plan,
        extraction_artifact=code, execution={"dataframe": frame}, source_catalog=workflow.schema_catalog(source, books, {}))
    normalized_ref = normalized.artifacts[0]
    assert normalized_ref != replacement.artifacts[0]
    assert "predecessor_dataset_id" not in ctx.artifact_store.require(normalized_ref).provenance

    # Only the normalized family survives this historical checkpoint.
    snapshot = ctx.artifact_store.snapshot()
    del snapshot["dataset_persistence_attempts"][dataset.id]
    del snapshot["datasets"][dataset.id]
    ctx = replace(ctx, artifact_store=StateArtifactStore(snapshot))
    from utils.dataset_artifacts import generated_dataset_persistence_journal_path
    journal = generated_dataset_persistence_journal_path(runtime_root=ctx.thread_storage, dataset_id=dataset.id)
    journal.rename(journal.with_suffix(".saved"))
    for receipt in (ctx.thread_storage.root / "nhanes-jobs").glob("*.json"):
        receipt.rename(receipt.with_suffix(".saved"))
    before = list(exports)
    replay = registry.invoke("nhanes-extract", args, context=ctx)
    assert replay.artifacts[0] == normalized_ref and replay.message.startswith("Reused Python preparation ")
    assert exports == before


def test_orphan_execution_receipt_does_not_authorize_invalid_replacement(tmp_path, monkeypatch):
    from epi_agent.protocol import ToolExecutionError
    from test_nhanes_mcp_workflow import field

    ctx, registry, exports, _ = _review_fixture(tmp_path, monkeypatch, {"DEMO_J": pd.DataFrame({"SEQN": [1], "AGE": [40]})})
    _, plan = _approve_native(ctx, registry, _review_plan([field("DEMO_J", "AGE")]))
    dataset = _extract_native(ctx, registry, plan)
    jobs = ctx.thread_storage.root / "nhanes-jobs"
    actual, = jobs.glob("*.json")
    orphan = json.loads(actual.read_text())
    orphan["artifact"]["artifact_id"] = orphan["artifact"]["content"]["id"] = "orphan-execution"
    key = hashlib.sha256(json.dumps([plan.id, plan.version, dataset.id, dataset.version]).encode()).hexdigest()
    (jobs / f"{key}.json").write_text(json.dumps(orphan))
    before = ctx.artifact_store.snapshot()
    paths = set(ctx.thread_storage.root.rglob("*"))
    downloaded = list(exports)
    with pytest.raises(ToolExecutionError) as error:
        registry.invoke("nhanes-extract", {"plan_id": plan.id, "plan_version": plan.version,
                        "predecessor_dataset_id": dataset.id, "predecessor_dataset_version": dataset.version}, context=ctx)
    assert error.value.code == "PREDECESSOR_FEEDBACK_REQUIRED"
    assert ctx.artifact_store.snapshot() == before and exports == downloaded
    assert set(ctx.thread_storage.root.rglob("*")) == paths


@pytest.mark.parametrize(("damage", "value"), [
    ("feedback.text", None), ("feedback.text", ""), ("feedback.text", " \t "), ("feedback.text", 7),
    ("dataset.study_id", "another-study"), ("dataset.thread_id", "another-thread"),
    ("dataset.kind", "analysis_dataset"), ("dataset.kind", "uploaded"),
    ("feedback.study_id", "another-study"), ("feedback.thread_id", "another-thread"),
    ("feedback.dataset", {"id": "unrelated", "version": 1}), ("feedback.storage_id", "unaddressable"),
    ("outer.study_id", "another-study"), ("outer.thread_id", "another-thread"),
    ("outer.plan_id", "other-plan"), ("outer.plan_version", 999),
    ("outer.extraction_code_id", "other-code"), ("outer.extraction_code_version", 999),
    ("outer.predecessor_dataset_id", "other-dataset"), ("outer.predecessor_dataset_version", 999),
    ("content.id", "other-dataset"), ("content.version", 999), ("content.kind", "analysis_dataset"),
    ("content.status", "superseded"), ("execution", "missing"), ("execution", "ambiguous"),
])
def test_invalid_restored_nhanes_retry_never_starts_work(tmp_path, monkeypatch, damage, value):
    from dataclasses import replace
    from epi_agent.protocol import ToolExecutionError
    from test_nhanes_mcp_workflow import field, review

    ctx, registry, calls, _ = _review_fixture(tmp_path, monkeypatch, {"DEMO_J": pd.DataFrame({"SEQN": [1], "AGE": [40]})})
    _, plan = _approve_native(ctx, registry, _review_plan([field("DEMO_J", "AGE")]))
    dataset = _extract_native(ctx, registry, plan)
    review(ctx, registry, "dbrag-request_dataset_review", {"dataset_id": dataset.id, "dataset_version": dataset.version},
           {"action": "revise", "feedback": "Retry this approved cohort."})
    feedback, = ctx.artifact_store.list_artifacts(kind="dataset_review_feedback")
    snapshot = ctx.artifact_store.snapshot()
    audit = snapshot["files"][feedback.id]["content"]
    record = snapshot["datasets"][dataset.id]
    group, _, key = damage.partition(".")
    if group == "feedback":
        if key == "text":
            if value is None:
                del audit["content"]["feedback"]
            else:
                audit["content"]["feedback"] = value
        elif key == "storage_id":
            snapshot["files"][value] = snapshot["files"].pop(feedback.id)
        else:
            audit["provenance"][key] = value
    elif group == "dataset":
        if key == "kind":
            record[key] = value
        else:
            record["provenance"][key] = value
    elif group == "execution":
        for lineage in (record["provenance"], audit["content"]):
            if value == "missing":
                del lineage["extraction_code_id"], lineage["extraction_code_version"]
            else:
                lineage.update(sql_id="another-execution", sql_version=1)
    else:
        # File-backed restored artifacts represent content and activation lineage separately.
        restored = dataset.model_dump()
        if group == "outer":
            restored["provenance"][key] = value
        else:
            restored["content"][key] = value
        snapshot["files"][dataset.id] = {"content": restored}
        del snapshot["datasets"][dataset.id]
    ctx = replace(ctx, artifact_store=StateArtifactStore(snapshot))
    before = list(calls)
    files = set(tmp_path.rglob("*"))
    monkeypatch.setattr(workflow, "dataset_persistence_lock", lambda **kwargs: pytest.fail("invalid control opened lock"))
    monkeypatch.setattr(workflow, "TemporaryDirectory", lambda **kwargs: pytest.fail("invalid control opened job"))
    with pytest.raises(ToolExecutionError):
        registry.invoke("nhanes-extract", {
            "plan_id": plan.id, "plan_version": plan.version, "predecessor_dataset_id": dataset.id,
            "predecessor_dataset_version": dataset.version,
        }, context=ctx)
    assert calls == before
    assert ctx.artifact_store.snapshot() == snapshot
    assert set(tmp_path.rglob("*")) == files


@pytest.mark.parametrize("damage", ["missing_version", "missing_id", "dangling", "stale", "nonpending", "cross_thread",
                                    "cross_study", "self_cycle", "two_node_cycle", "dangling_grandparent"])
def test_fresh_retry_rejects_unapprovable_ancestry_before_lock(tmp_path, monkeypatch, damage):
    from dataclasses import replace
    from epi_agent.protocol import ToolExecutionError
    from test_nhanes_mcp_workflow import field, review

    ctx, registry, calls, _ = _review_fixture(tmp_path, monkeypatch, {"DEMO_J": pd.DataFrame({"SEQN": [1], "AGE": [40]})})
    _, plan = _approve_native(ctx, registry, _review_plan([field("DEMO_J", "AGE")]))
    first = _extract_native(ctx, registry, plan)
    def feedback(dataset):
        review(ctx, registry, "dbrag-request_dataset_review", {"dataset_id": dataset.id, "dataset_version": dataset.version},
               {"action": "revise", "feedback": "Prepare this approved cohort again."})

    def retry_args(dataset):
        return {"plan_id": plan.id, "plan_version": plan.version, "predecessor_dataset_id": dataset.id,
                "predecessor_dataset_version": dataset.version}

    feedback(first)
    second = registry.invoke("nhanes-extract", retry_args(first), context=ctx).artifacts[0]
    feedback(second)
    snapshot = ctx.artifact_store.snapshot()
    ancestor = snapshot["datasets"][first.id]
    edge = snapshot["datasets"][second.id]["provenance"]
    if damage == "missing_version":
        del edge["predecessor_dataset_version"]
    elif damage == "missing_id":
        del edge["predecessor_dataset_id"]
    elif damage == "dangling":
        edge["predecessor_dataset_id"] = "missing"
    elif damage == "stale":
        edge["predecessor_dataset_version"] += 1
    elif damage == "nonpending":
        ancestor["status"] = "superseded"
    elif damage == "cross_thread":
        ancestor["provenance"]["thread_id"] = "other-thread"
    elif damage == "cross_study":
        ancestor["provenance"]["study_id"] = "other-study"
    elif damage == "self_cycle":
        edge["predecessor_dataset_id"] = second.id
    else:
        ancestor["provenance"].update(predecessor_dataset_id=second.id if damage == "two_node_cycle" else "missing",
                                      predecessor_dataset_version=second.version)
    ctx = replace(ctx, artifact_store=StateArtifactStore(snapshot))
    before = list(calls)
    files = set(tmp_path.rglob("*"))
    monkeypatch.setattr(workflow, "dataset_persistence_lock", lambda **kwargs: pytest.fail("invalid ancestry opened lock"))
    monkeypatch.setattr(workflow, "TemporaryDirectory", lambda **kwargs: pytest.fail("invalid ancestry opened job"))
    with pytest.raises(ToolExecutionError) as error:
        registry.invoke("nhanes-extract", retry_args(second), context=ctx)
    assert error.value.code == "PREDECESSOR_LINEAGE_MISMATCH"
    assert ctx.artifact_store.snapshot() == snapshot
    assert calls == before and set(tmp_path.rglob("*")) == files


@pytest.fixture(scope="module")
def restored_ancestry_chain(tmp_path_factory):
    from test_nhanes_mcp_workflow import field, review
    root = tmp_path_factory.mktemp("restored-chain")
    with pytest.MonkeyPatch.context() as patch:
        ctx, registry, calls, _ = _review_fixture(root, patch, {"DEMO_J": pd.DataFrame({"SEQN": [1], "AGE": [40]})})
        _, plan = _approve_native(ctx, registry, _review_plan([field("DEMO_J", "AGE")]))
        first = _extract_native(ctx, registry, plan)
        datasets = [first]
        for _ in range(3):
            last = datasets[-1]
            review(ctx, registry, "dbrag-request_dataset_review", {"dataset_id": last.id, "dataset_version": last.version},
                   {"action": "revise", "feedback": "Retry this same plan."})
            if len(datasets) < 3:
                retry = registry.invoke("nhanes-extract", {"plan_id": plan.id, "plan_version": plan.version,
                    "predecessor_dataset_id": last.id, "predecessor_dataset_version": last.version}, context=ctx)
                datasets.append(ctx.artifact_store.require(retry.artifacts[0]))
        age = field("DEMO_J", "AGE")
        _, separate = _approve_native(ctx, registry, _review_plan([age], filters=[
            {"value_constraints": [dict(age, operator=">=", value=30)]},
        ]))
        unrelated = _extract_native(ctx, registry, separate)
        review(ctx, registry, "dbrag-request_dataset_review", {"dataset_id": unrelated.id, "dataset_version": unrelated.version},
               {"action": "revise", "feedback": "Revise this independent cohort."})
        yield root, ctx, registry, calls, plan, datasets, unrelated


@pytest.mark.parametrize(("where", "key", "value"), [
    ("record", "id", "different-id"), ("record", "version", True), ("record", "version", "1"),
    ("outer", "study_id", "different"), ("outer", "thread_id", "different"),
    ("inner", "plan_id", "different"), ("inner", "plan_version", 999),
    ("outer", "predecessor_dataset_id", "alternate-pending"), ("inner", "predecessor_dataset_version", 999),
    ("inner", "extraction_code_id", "different"), ("inner", "extraction_code_version", True),
    ("execution", "missing", {}), ("execution", "python-id-only", {"extraction_code_id": "py"}),
    ("execution", "python-version-only", {"extraction_code_version": 1}),
    ("execution", "sql-id-only", {"sql_id": "sql"}), ("execution", "sql-version-only", {"sql_version": 1}),
    ("execution", "both", {"extraction_code_id": "py", "extraction_code_version": 1, "sql_id": "sql", "sql_version": 1}),
    ("execution", "mixed", {"extraction_code_id": "py", "sql_version": 1}),
    ("execution", "blank", {"extraction_code_id": "  ", "extraction_code_version": 1}),
    ("execution", "boolean", {"extraction_code_id": "py", "extraction_code_version": True}),
    ("execution", "false-sql", {"sql_id": "sql", "sql_version": 1}),
    ("execution", "zero", {"sql_id": "sql", "sql_version": 0}),
    ("execution", "string", {"sql_id": "sql", "sql_version": "1"}),
])
def test_restored_ancestor_identity_guards_extraction_and_approval(restored_ancestry_chain, monkeypatch, where, key, value):
    from copy import deepcopy
    from dataclasses import replace
    from epi_agent.protocol import ArtifactRef, ToolExecutionError

    root, ctx, registry, calls, plan, (first, middle, child), _ = restored_ancestry_chain
    saved = ctx.artifact_store.snapshot()
    alternate = deepcopy(saved["datasets"][first.id])
    alternate["id"] = "alternate-pending"
    saved["datasets"][alternate["id"]] = alternate
    record = saved["datasets"][middle.id]
    if where == "record":
        record[key] = value
    elif where == "execution":
        lineage = record["provenance"]
        for field in ("extraction_code_id", "extraction_code_version", "sql_id", "sql_version"):
            lineage.pop(field, None)
        lineage.update(value)
    else:
        stored = middle.model_dump()
        lineage = stored["provenance"] if where == "outer" else stored["content"]["provenance"]
        lineage[key] = value
        saved["files"][middle.id] = {"artifact_id": middle.id, "kind": "subset", "status": middle.status, "content": stored}
        del saved["datasets"][middle.id]
    ctx = replace(ctx, artifact_store=StateArtifactStore(saved))
    ref = ArtifactRef(id=child.id, version=child.version, kind="subset")
    paths, before = set(root.rglob("*")), list(calls)
    with pytest.raises((ValueError, KeyError)):
        ctx.artifact_store.activate_dataset(ref)
    assert ctx.artifact_store.snapshot() == saved
    monkeypatch.setattr(workflow, "dataset_persistence_lock", lambda **kw: pytest.fail("invalid ancestry opened lock"))
    with pytest.raises(ToolExecutionError):
        registry.invoke("nhanes-extract", {"plan_id": plan.id, "plan_version": plan.version,
                        "predecessor_dataset_id": child.id, "predecessor_dataset_version": child.version}, context=ctx)
    assert ctx.artifact_store.snapshot() == saved and calls == before and set(root.rglob("*")) == paths


@pytest.mark.parametrize("misfile", ["plan", "feedback", "feedback-envelope", "plan-envelope"])
def test_exact_semantic_references_prevent_redirected_supersession(restored_ancestry_chain, monkeypatch, misfile):
    from copy import deepcopy
    from dataclasses import replace
    from epi_agent.protocol import ArtifactRef, ToolExecutionError

    root, ctx, registry, calls, original, (first, _, child), unrelated = restored_ancestry_chain
    ctx = replace(ctx, artifact_store=StateArtifactStore(ctx.artifact_store.snapshot()))
    feedbacks = {f.content["dataset_id"]: f for f in ctx.artifact_store.list_artifacts(kind="dataset_review_feedback")}
    def revision(parent):
        event = feedbacks[parent.id]
        return ctx.artifact_store.save_dataset_plan(DatasetPlan.model_validate(original.content), status="approved",
            provenance={"thread_id": ctx.thread_id, "nhanes_revision_feedback": {"id": event.id, "version": event.version}})
    chosen, other = revision(first), revision(unrelated)
    saved = ctx.artifact_store.snapshot()
    # Two independently prepared pending datasets with different genuine human feedback.
    saved["datasets"][child.id]["provenance"].update(plan_id=chosen.id, plan_version=chosen.version)
    for k in ("predecessor_dataset_id", "predecessor_dataset_version"):
        saved["datasets"][child.id]["provenance"].pop(k)
    target, substitute = (chosen, other) if misfile.startswith("plan") else (feedbacks[first.id], feedbacks[unrelated.id])
    if misfile.endswith("-envelope"):
        saved["files"][target.id]["artifact_id"] = substitute.id
    else:
        saved["files"][target.id] = deepcopy(saved["files"][substitute.id])
    ctx = replace(ctx, artifact_store=StateArtifactStore(saved))
    paths, before = set(root.rglob("*")), list(calls)
    with pytest.raises((ValueError, KeyError)):
        ctx.artifact_store.activate_dataset(ArtifactRef(id=child.id, kind="subset", version=child.version))
    assert ctx.artifact_store.snapshot() == saved
    monkeypatch.setattr(workflow, "dataset_persistence_lock", lambda **kw: pytest.fail("misfiled reference opened lock"))
    with pytest.raises(ToolExecutionError):
        registry.invoke("nhanes-extract", {"plan_id": chosen.id, "plan_version": chosen.version}, context=ctx)
    assert ctx.artifact_store.snapshot() == saved and calls == before and set(root.rglob("*")) == paths


def test_review_preserves_requested_python_subset_identity(restored_ancestry_chain):
    from dataclasses import replace
    from epi_agent.protocol import ToolExecutionError
    from test_nhanes_mcp_workflow import review

    _, ctx, registry, _, _, (first, _, child), _ = restored_ancestry_chain
    saved = ctx.artifact_store.snapshot()
    saved["files"][first.id] = {"artifact_id": child.id, "kind": "subset", "status": child.status,
                                "content": child.model_dump()}
    ctx = replace(ctx, artifact_store=StateArtifactStore(saved))
    with pytest.raises(ToolExecutionError):
        review(ctx, registry, "dbrag-request_dataset_review", {"dataset_id": first.id, "dataset_version": first.version},
               {"action": "approve"}, check_interrupt=lambda _: pytest.fail("review displayed the wrong subset"))
    assert ctx.artifact_store.snapshot() == saved


def test_generic_python_analysis_metadata_preserves_dataset_activation():
    store = StateArtifactStore()
    dataset = store.save_dataset({"id": "analysis-result", "kind": "analysis_dataset", "status": "pending_review",
                                 "version": 1, "provenance": {"language": "python", "code_sha256": "a" * 64}})
    assert store.dataset_for_review(dataset.id, dataset.version)[1] is None
    assert store.activate_dataset(dataset) == dataset
    assert store.require(dataset).status == "active"


@pytest.mark.parametrize("state", ["promoted", "committed"])
@pytest.mark.parametrize("damage", ["feedback_envelope", "predecessor_envelope", "feedback_version", "predecessor_version"])
def test_durable_python_replacement_binds_raw_references(restored_ancestry_chain, state, damage):
    from dataclasses import replace
    from epi_agent.db_rag import tools as db
    from epi_agent.protocol import ToolExecutionError

    _, ctx, _, _, _, (_, middle, child), _ = restored_ancestry_chain
    saved = ctx.artifact_store.snapshot()
    attempt = ctx.artifact_store.get_dataset_persistence_attempt(child.id)
    attempt["state"] = state
    db._validate_attempt_replacement_control(ctx, attempt=attempt, lineage=attempt["lineage"])
    control = attempt["replacement"]
    if damage == "feedback_envelope":
        saved["files"][control["feedback_id"]]["artifact_id"] = "other-feedback"
    elif damage == "predecessor_envelope":
        saved["files"][middle.id] = {"artifact_id": "other-subset", "kind": "subset", "status": middle.status,
                                     "content": middle.model_dump()}
        del saved["datasets"][middle.id]
    else:
        control[damage] = True
    ctx = replace(ctx, artifact_store=StateArtifactStore(saved))
    with pytest.raises(ToolExecutionError) as exc:
        db._validate_attempt_replacement_control(ctx, attempt=attempt, lineage=attempt["lineage"])
    assert exc.value.code == "DATASET_DURABLE_COLLISION"
    assert ctx.artifact_store.snapshot() == saved


def test_committed_python_replay_rejects_misfiled_feedback_without_new_work(restored_ancestry_chain, monkeypatch):
    from dataclasses import replace
    from epi_agent.protocol import ToolExecutionError
    root, ctx, registry, calls, plan, (_, middle, child), _ = restored_ancestry_chain
    args = {"plan_id": plan.id, "plan_version": plan.version, "predecessor_dataset_id": middle.id,
            "predecessor_dataset_version": middle.version}
    saved = ctx.artifact_store.snapshot()
    control = saved["dataset_persistence_attempts"][child.id]["replacement"]
    saved["files"][control["feedback_id"]]["artifact_id"] = "misfiled-feedback"
    ctx = replace(ctx, artifact_store=StateArtifactStore(saved))
    monkeypatch.setattr(workflow, "TemporaryDirectory", lambda **kw: pytest.fail("damaged replay started a worker"))
    before, paths = list(calls), set(root.rglob("*"))
    with pytest.raises(ToolExecutionError) as exc:
        registry.invoke("nhanes-extract", args, context=ctx)
    assert exc.value.code == "PREDECESSOR_LINEAGE_MISMATCH"
    assert ctx.artifact_store.snapshot() == saved and calls == before and set(root.rglob("*")) == paths


def _registered_file(dataset):
    return {"artifact_id": dataset.id, "kind": dataset.kind, "status": dataset.status, "content": dataset.model_dump()}


@pytest.mark.parametrize("languages", ["sql-file", "python-file", "identical"])
@pytest.mark.parametrize("entry", ["review", "activate"])
def test_duplicate_dataset_registration_cannot_choose_an_approval_target(restored_ancestry_chain, languages, entry):
    from dataclasses import replace
    from epi_agent.protocol import ArtifactRef, ToolExecutionError
    from test_nhanes_mcp_workflow import review
    _, ctx, registry, _, _, (first, _, _), _ = restored_ancestry_chain
    saved = ctx.artifact_store.snapshot()
    envelope = _registered_file(first)
    if languages != "identical":
        sql = dict(first.provenance)
        for key in ("language", "code_sha256", "extraction_code_id", "extraction_code_version"):
            del sql[key]
        sql.update(sql_id="historical-sql", sql_version=1)
        if languages == "sql-file":
            envelope["content"]["provenance"] = envelope["content"]["content"]["provenance"] = sql
        else:
            saved["datasets"][first.id]["provenance"] = sql
    saved["files"][first.id] = envelope
    saved["active_dataset_id"] = "prior-selection"
    ctx = replace(ctx, artifact_store=StateArtifactStore(saved))
    if entry == "review":
        with pytest.raises(ToolExecutionError) as error:
            review(ctx, registry, "dbrag-request_dataset_review", {"dataset_id": first.id, "dataset_version": first.version},
                   {"action": "approve"}, check_interrupt=lambda _: pytest.fail("ambiguous dataset reached review"))
        assert error.value.code == "DATASET_LINEAGE_INVALID"
    else:
        with pytest.raises(ValueError, match="registr"):
            ctx.artifact_store.activate_dataset(ArtifactRef(id=first.id, kind="subset", version=first.version))
    assert ctx.artifact_store.snapshot() == saved


@pytest.mark.parametrize("entry", ["fresh", "promoted", "committed"])
def test_duplicate_python_ancestor_rejected_before_work_or_static_replay(restored_ancestry_chain, monkeypatch, entry):
    from dataclasses import replace
    from epi_agent.db_rag import tools as db
    from epi_agent.protocol import ToolExecutionError
    root, ctx, registry, calls, plan, (_, parent, child), _ = restored_ancestry_chain
    saved = ctx.artifact_store.snapshot()
    saved["files"][parent.id] = _registered_file(parent)
    ctx = replace(ctx, artifact_store=StateArtifactStore(saved))
    before, paths = list(calls), set(root.rglob("*"))
    monkeypatch.setattr(workflow, "dataset_persistence_lock", lambda **kw: pytest.fail("ambiguous ancestor opened a lock"))
    if entry == "fresh":
        with pytest.raises(ToolExecutionError) as error:
            registry.invoke("nhanes-extract", {"plan_id": plan.id, "plan_version": plan.version,
                            "predecessor_dataset_id": child.id, "predecessor_dataset_version": child.version}, context=ctx)
        assert error.value.code == "PREDECESSOR_LINEAGE_MISMATCH"
    else:
        attempt = ctx.artifact_store.get_dataset_persistence_attempt(child.id)
        attempt["state"] = entry
        with pytest.raises(ToolExecutionError) as error:
            db._validate_attempt_replacement_control(ctx, attempt=attempt, lineage=attempt["lineage"])
        assert error.value.code == "DATASET_DURABLE_COLLISION"
    assert ctx.artifact_store.snapshot() == saved and calls == before and set(root.rglob("*")) == paths


@pytest.mark.parametrize("native_placeholder", [False, True])
def test_file_only_python_approval_preserves_nonrecord_native_placeholder(restored_ancestry_chain, native_placeholder):
    from dataclasses import replace
    from test_nhanes_mcp_workflow import review
    _, ctx, registry, _, _, (dataset, _, _), _ = restored_ancestry_chain
    saved = ctx.artifact_store.snapshot()
    saved["files"][dataset.id] = _registered_file(dataset)
    del saved["datasets"][dataset.id]
    if native_placeholder:
        saved["datasets"][dataset.id] = None
    ctx = replace(ctx, artifact_store=StateArtifactStore(saved))
    review(ctx, registry, "dbrag-request_dataset_review", {"dataset_id": dataset.id, "dataset_version": dataset.version},
           {"action": "approve"})
    assert ctx.artifact_store.require(dataset.id).status == "active"
    assert ctx.artifact_store.snapshot()["active_dataset_id"] == dataset.id


@pytest.mark.parametrize("file_placeholder", [None, {"legacy": "placeholder"}])
def test_native_only_python_approval_preserves_nonrecord_file_placeholder(restored_ancestry_chain, file_placeholder):
    from dataclasses import replace
    from epi_agent.protocol import ArtifactRef
    from test_nhanes_mcp_workflow import review
    _, ctx, registry, _, _, (dataset, _, _), _ = restored_ancestry_chain
    saved = ctx.artifact_store.snapshot()
    saved["files"][dataset.id] = file_placeholder
    ctx = replace(ctx, artifact_store=StateArtifactStore(saved))
    ref = ArtifactRef(id=dataset.id, kind=dataset.kind, version=dataset.version)
    assert ctx.artifact_store.require_nhanes_reference(ref).id == dataset.id
    review(ctx, registry, "dbrag-request_dataset_review", {"dataset_id": dataset.id, "dataset_version": dataset.version},
           {"action": "approve"})
    result = ctx.artifact_store.snapshot()
    assert result["files"][dataset.id] == file_placeholder
    assert result["datasets"][dataset.id]["status"] == "active"
    assert result["active_dataset_id"] == dataset.id
