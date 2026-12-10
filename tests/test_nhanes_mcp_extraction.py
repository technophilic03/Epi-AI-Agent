import hashlib
from pathlib import Path
from importlib.util import find_spec

import pytest

from epi_agent.artifacts import DatasetPlan, StateArtifactStore
from epi_agent.protocol import ToolContext, ToolExecutionError
from epi_agent.studies import StudyRegistry
from utils.user_storage import UserStorageLayout

STUDY = "nhanes-2017-2018"
CYCLE = "2017-2018"


def feature():
    assert find_spec("epi_agent.nhanes_mcp"), "NHANES extraction provider must be registered"
    from epi_agent.nhanes_mcp import provider
    return provider


def settings(tmp_path):
    return {"EPI_NHANES_MCP_CYCLES": CYCLE, "NHANES_MCP_CACHE": str(tmp_path / "cache")}


def context(tmp_path):
    studies = feature().bind_studies(StudyRegistry(), settings(tmp_path))
    return ToolContext(studies=studies, artifact_store=StateArtifactStore(), thread_id="thread",
                       thread_storage=UserStorageLayout(tmp_path).thread("owner", "thread"), policy=None)


def ref(table, column):
    return {"source": STUDY, "table": table, "column": column}


def plan():
    return DatasetPlan(study_id=STUDY, goal="Ages", row_definition="one row per participant",
                       required_fields=[ref("DEMO_J", "SEQN")],
                       concepts=[{"concept_id": "age", "label": "Age", "fields": [ref("DEMO_J", "RIDAGEYR")]}])


def test_unapproved_extraction_never_starts_mcp(tmp_path, monkeypatch):
    ctx = context(tmp_path)
    draft = ctx.artifact_store.save_dataset_plan(plan())
    monkeypatch.setattr(feature(), "run_session", lambda *_a, **_k: pytest.fail("participant data call before approval"))
    with pytest.raises(ToolExecutionError) as error:
        feature().extract({"plan_id": draft.id, "plan_version": draft.version}, ctx)
    assert error.value.code == "PLAN_VERSION_NOT_APPROVED"


def test_inspect_uses_only_cdc_codebook(tmp_path, monkeypatch):
    feature()
    monkeypatch.setenv("NHANES_MCP_CACHE", str(tmp_path))
    from epi_agent.nhanes_mcp import server
    source_snapshot = server._source_snapshot

    def guard_participant_snapshot(table, cycle, extension):
        if extension == "xpt":
            pytest.fail("metadata read participant records")
        return source_snapshot(table, cycle, extension)

    monkeypatch.setattr(server, "_source_snapshot", guard_participant_snapshot)

    load_catalog = server._load_catalog

    def guarded_catalog():
        reader = load_catalog()
        monkeypatch.setattr(
            reader, "load_xpt", lambda *_: pytest.fail("metadata read participant records")
        )
        return reader

    monkeypatch.setattr(server, "_load_catalog", guarded_catalog)
    cache = tmp_path / CYCLE
    cache.mkdir()
    monkeypatch.setattr(server.catalog, "CACHE", tmp_path)
    book = cache / "DEMO_J.htm"
    book.write_text(
        "<dl><dt>Variable Name:</dt><dd>SEQN</dd>"
        "<dt>SAS Label:</dt><dd>Respondent sequence number</dd></dl>",
        encoding="utf-8",
    )
    result = server.table_codebook(CYCLE, "DEMO_J")
    assert result["fields"]["SEQN"]["label"] == "Respondent sequence number"
    assert result["sha256"] == hashlib.sha256(book.read_bytes()).hexdigest()


def test_disabled_provider_preserves_studies():
    registry = StudyRegistry()
    assert feature().bind_studies(registry, {}) is registry


def test_existing_local_approved_plan_uses_original_database_after_opt_in(tmp_path):
    from dataclasses import replace
    from types import SimpleNamespace
    import duckdb
    from db_rag.catalog import SchemaCatalog
    from epi_agent.db_rag.tools import build_db_rag_tool_registry
    from epi_agent.studies import StudyBundle

    path = tmp_path / "original.duckdb"
    with duckdb.connect(str(path)) as db:
        db.execute("CREATE TABLE DEMO_J AS SELECT 1 AS SEQN, 42 AS RIDAGEYR")
    catalog = SchemaCatalog({"columns": [dict(ref("DEMO_J", c), description=c) for c in ("SEQN", "RIDAGEYR")]})
    local = StudyBundle(STUDY, "Installed NHANES", None, catalog, {STUDY: SimpleNamespace(path=path)}, source_id=STUDY)
    ctx = replace(context(tmp_path), studies=StudyRegistry([local]))
    approved = ctx.artifact_store.save_dataset_plan(plan(), status="approved")
    enabled = feature().bind_studies(ctx.studies, settings(tmp_path))
    ctx = replace(ctx, studies=enabled)
    result = build_db_rag_tool_registry(studies=enabled).invoke("dbrag-validate_and_extract",
        {"plan_id": approved.id, "plan_version": 1, "sql": "SELECT SEQN, RIDAGEYR FROM DEMO_J"}, context=ctx)
    data = ctx.artifact_store.require(result.artifacts[0])
    assert data.content["provenance"]["source"] == "db_rag_sql"
    assert data.content["row_count"] == 1


def test_large_codebooks_keep_actionable_evidence_and_continuations(tmp_path, monkeypatch):
    import json
    from epi_agent.nhanes_mcp.workflow import codebooks
    from epi_agent.protocol import serialize_tool_result
    ctx = context(tmp_path)
    tables = ["DEMO_J", "DIQ_J", "MCQ_J"]
    fields = {f"C{i}": {"label": "Long clinical label " * 4, "question": "Question text " * 15,
                          "values": [{"code": str(j), "description": "Clinical coding " * 8} for j in range(20)]}
              for i in range(45)}
    monkeypatch.setattr(feature(), "run_session", lambda *_: [{"table": t, "cycle": CYCLE, "fields": fields, "sha256": "ab" * 32} for t in tables])
    result = codebooks({"study_id": STUDY, "tables": tables, "offset": 0}, ctx)
    payload = json.loads(json.loads(serialize_tool_result(result))["message"])
    assert "codebooks" in payload, payload
    for book in payload["codebooks"]:
        assert book["fields"][0]["column"] == "C0"
        assert book["next_offset"] == len(book["fields"])
        assert book["fields"][0]["next_value_offset"] > 0
