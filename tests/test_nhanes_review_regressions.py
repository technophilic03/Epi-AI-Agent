"""Native regressions for reviewed physical inputs, cache recovery and operator evidence."""
from datetime import date, time
import hashlib
import json

import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
import pyreadstat
import pytest

from epi_agent.db_rag.tools import build_db_rag_tool_registry
from epi_agent.nhanes_mcp import provider
from test_nhanes_mcp_workflow import CYCLE, SOURCE, STUDY, field
from test_nhanes_python_extraction import _approve_native, _extract_native, _review_plan, context


def local_sources(tmp_path, monkeypatch, frames, *, formats=None):
    raw = tmp_path / "raw"
    raw.mkdir()
    cache = tmp_path / "cache"
    monkeypatch.setenv("NHANES_MCP_CACHE", str(cache))
    from epi_agent.nhanes_mcp import server
    monkeypatch.setattr(server.catalog, "CACHE", cache)
    monkeypatch.setattr(server.catalog, "LOCAL_DATA", raw)
    monkeypatch.setattr(server.catalog, "_get", lambda urls: pytest.fail(f"Unexpected download {urls}"))
    (cache / CYCLE).mkdir(parents=True)
    for table, frame in frames.items():
        pyreadstat.write_xport(frame, raw / f"{table}.xpt", table_name=table, file_format_version=5,
                               variable_format=(formats or {}).get(table))
        (cache / CYCLE / f"{table}.htm").write_text("".join(
            f"<dl><dt>Variable Name:</dt><dd>{col}</dd></dl>" for col in frame))

    def facade(source, calls, job=None):
        with monkeypatch.context() as env:
            if job:
                env.setenv("EPI_NHANES_JOB", str(job))
            return [getattr(server, name)(**args) for name, args in calls]

    monkeypatch.setattr(provider, "run_session", facade)
    ctx = context(tmp_path)
    registry = build_db_rag_tool_registry(studies=ctx.studies)
    registry.invoke("nhanes-codebooks", {"study_id": STUDY, "tables": list(frames)}, context=ctx)
    return ctx, registry, raw


@pytest.mark.parametrize(("predicate", "ids", "values"), [
    ("RESPONSE IS NULL", [2, 4], [None, None]),
    ("NOT (RESPONSE = '1')", [1], ["01"]),
    (None, [1, 2, 3, 4], ["01", None, "1", None]),
])
def test_xport_character_response(tmp_path, monkeypatch, predicate, ids, values):
    table = "DEMO_J"
    source = pd.DataFrame({"SEQN": [1., 2., 3., 4.], "RESPONSE": ["01", None, "1", "  "]})
    ctx, registry, _ = local_sources(tmp_path, monkeypatch, {table: source})
    ref = field(table, "RESPONSE")
    filters = [dict(predicate=predicate, referenced_columns=[ref])] if predicate else []
    _, plan = _approve_native(ctx, registry, _review_plan([ref], filters=filters))
    data = pd.read_parquet(_extract_native(ctx, registry, plan).content["path"])
    assert data.SEQN.tolist() == ids
    assert [None if pd.isna(value) else value for value in data.RESPONSE] == values


@pytest.mark.parametrize("missing_only", [False, True])
def test_xport_preserves_native_dates_times_and_date_looking_text(tmp_path, monkeypatch, missing_only):
    table = "DEMO_J"
    original = pd.DataFrame({
        "SEQN": [1., 2., 3.],
        "VISDATE": [date(2020, 2, 1), None, date(2020, 2, 3)],
        "VISTIME": [time(8), None, time(12, 30)],
        "TEXTDATE": ["2020-02-01", "  ", "2020-02-03"],
    })
    ctx, registry, _ = local_sources(tmp_path, monkeypatch, {table: original},
                                     formats={table: {"VISDATE": "DATE9", "VISTIME": "TIME8"}})
    from epi_agent.nhanes_mcp import server
    loaded, _ = server.catalog.load_xpt(table, CYCLE)
    expectation = pa.Table.from_pandas(loaded, preserve_index=False)
    assert expectation.schema.field("VISDATE").type == pa.date32()
    assert expectation.schema.field("VISTIME").type == pa.time64("us")

    filters = []
    if missing_only:
        filters = [dict(value_constraints=[dict(field(table, "SEQN"), operator="=", value=2)])]
        expectation = expectation.slice(1, 1)
    fields = [field(table, col) for col in original if col != "SEQN"]
    _, plan = _approve_native(ctx, registry, _review_plan(fields, filters=filters))
    dataset = _extract_native(ctx, registry, plan)
    saved = pq.read_table(dataset.content["path"])
    for col in ("VISDATE", "VISTIME"):
        assert saved.schema.field(col).type == expectation.schema.field(col).type
        assert saved[col].to_pylist() == expectation[col].to_pylist()
    assert saved.schema.field("TEXTDATE").type == pa.string()
    assert saved["TEXTDATE"].to_pylist() == ([None] if missing_only else ["2020-02-01", None, "2020-02-03"])


@pytest.mark.parametrize(("method", "values"), [
    ("count", [2, 0]), ("min", ["01", None]), ("max", ["2", None]),
])
def test_xport_character_aggregate(tmp_path, monkeypatch, method, values):
    table = "DEMO_J"
    source = pd.DataFrame({"SEQN": [1., 1., 1., 2., 2.], "RESPONSE": ["2", None, "01", None, None]})
    ctx, registry, _ = local_sources(tmp_path, monkeypatch, {table: source})
    ref = field(table, "RESPONSE")
    _, plan = _approve_native(ctx, registry, _review_plan([ref], reductions=[
        dict(source=SOURCE, table=table, strategy="aggregate", group_by=[field(table, "SEQN")],
             aggregates=[dict(function=method, field=ref)])]))
    data = pd.read_parquet(_extract_native(ctx, registry, plan).content["path"])
    assert data.SEQN.tolist() == [1, 2]
    assert [None if pd.isna(value) else value for value in data.RESPONSE] == values


@pytest.mark.parametrize("valid_replacement", [True, False])
def test_discovery_repairs_only_valid_codebook(tmp_path, monkeypatch, valid_replacement):
    monkeypatch.setenv("NHANES_MCP_CACHE", str(tmp_path))
    from epi_agent.nhanes_mcp import server
    monkeypatch.setattr(server.catalog, "CACHE", tmp_path)
    folder = tmp_path / CYCLE
    folder.mkdir()
    cache = folder / "DEMO_J.htm"
    original = b"<html>corrupt</html>"
    cache.write_bytes(original)
    valid = b"<dl><dt>Variable Name:</dt><dd>SEQN</dd></dl>"
    downloads = []

    def replacement(urls):
        assert urls[0].endswith("DEMO_J.htm")
        downloads.append(urls[0])
        return valid if valid_replacement else b"<html>invalid replacement</html>", urls[0]

    monkeypatch.setattr(server.catalog, "_get", replacement)
    if valid_replacement:
        book = server.table_codebook(CYCLE, "DEMO_J")
        assert cache.read_bytes() == valid
        assert book["fields"].keys() == {"SEQN"}
        assert book["sha256"] == hashlib.sha256(valid).hexdigest()
        assert book["acquisition"]["kind"] == "cdc_download"
        assert server.table_codebook(CYCLE, "DEMO_J")["acquisition"]["kind"] == "upstream_cache"
        job = tmp_path / "job"
        job.mkdir()
        stale = hashlib.sha256(original).hexdigest()
        (job / "approved.json").write_text(json.dumps(dict(
            cycle=CYCLE, tables={"DEMO_J": {"columns": ["SEQN"], "codebook_sha256": stale}})))
        monkeypatch.setenv("EPI_NHANES_JOB", str(job))
        with pytest.raises(ValueError, match="codebook changed"):
            server.export_source("DEMO_J")
    else:
        with pytest.raises(ValueError, match="codebook"):
            server.table_codebook(CYCLE, "DEMO_J")
        assert cache.read_bytes() == original
    assert len(downloads) == 1
    assert not list(folder.glob("*.xpt*"))


@pytest.fixture
def operator_sources(tmp_path, monkeypatch):
    demo = pd.DataFrame(dict(SEQN=[1., 2., 3., 4.], RIDAGEYR=[18., 24., 35., 58.],
                             WTINT2YR=[10., 20., 30., 40.], SDMVSTRA=[1., 1., 2., 2.], SDMVPSU=[1., 2., 1., 2.]))
    diabetes = pd.DataFrame(dict(SEQN=[1., 2., 3., 4.], DIQ010=[1., 1., 3., 9.]))
    demo["AUXCODE"] = ["01", " ", "03", "04"]
    ctx, registry, raw = local_sources(tmp_path, monkeypatch, {"DEMO_J": demo, "DIQ_J": diabetes})
    outputs = [field("DEMO_J", col) for col in demo if col not in {"SEQN", "AUXCODE"}] + [
        dict(field("DEMO_J", "AUXCODE"), output_column="original_code"), field("DIQ_J", "DIQ010")]
    draft = _review_plan(outputs, operations=[
        dict(name="join", source=SOURCE, left_table="DEMO_J", right_table="DIQ_J", join_type="left",
             key_pairs=[dict(left_column="SEQN", right_column="SEQN")])])
    return ctx, registry, raw, draft


@pytest.mark.parametrize("language", ["python", "sql"])
def test_operator_verify_files_checks_native_receipt(tmp_path, operator_sources, language):
    from scripts.smoke_nhanes_mcp_extraction_real import verify_files
    ctx, registry, raw, draft = operator_sources
    _, plan = _approve_native(ctx, registry, draft)
    if language == "python":
        dataset = _extract_native(ctx, registry, plan)
    else:
        # Exercise the retained SQL producer and persistence interfaces with the
        # historical operator receipt, using the very same approved plan and XPTs.
        import duckdb
        from db_rag.service.sql_service import execute_validated_extraction_sql, validate_extraction_sql
        from epi_agent.artifacts import DatasetPlan
        from epi_agent.db_rag import tools as db
        from epi_agent.nhanes_mcp import transform, workflow

        contract = DatasetPlan.model_validate(plan.content)
        books = {table: ctx.artifact_store.require(book_id).content for table, book_id in contract.source_codebooks.items()}
        sql, needed, derived = transform.compile_plan(contract, SOURCE, books)
        database = tmp_path / "sources.duckdb"
        sources = []
        with duckdb.connect(str(database)) as conn:
            for table in sorted(needed):
                xpt = raw / f"{table}.xpt"
                conn.register("raw", pyreadstat.read_xport(xpt)[0])
                conn.execute(f"create table {table} as select * from raw")
                sources.append({"table": table, "xpt_sha256": hashlib.sha256(xpt.read_bytes()).hexdigest()})
        columns = db._plan_columns(contract)
        inputs = [field(table, col) for table, selected in needed.items() for col in selected]
        validated = validate_extraction_sql(sql=sql, approved_tables=list(needed), approved_columns=inputs,
                                            approved_output_columns=columns, database_path=database)
        result = execute_validated_extraction_sql(validated, source_tables=list(needed), database_path=database)
        details = dict(plan_id=plan.id, plan_version=plan.version, transformation=validated.sql,
                       sources=sources, calls=[{"tool": "export_source", "arguments": {"table": t}} for t in needed])
        record = db._validated_sql_artifact(ctx, plan_id=plan.id, plan_version=plan.version, plan=contract,
            validated=validated, origin="nhanes_mcp_reviewed_plan", tables=list(needed), columns=columns, source_run=details)
        source = provider.source_for(ctx.studies.require(STUDY))
        saved = db._persist_extraction_result(dict(plan_id=plan.id, plan_version=plan.version), ctx, stored_plan=plan,
            plan=contract, sql_artifact=record, validated=validated, execution=result,
            source_catalog=workflow.schema_catalog(source, books, derived))
        dataset = ctx.artifact_store.require(saved.artifacts[0])
    excluded = SOURCE + "::DEMO_J::RIAGENDR"
    checked = verify_files(dataset, plan, excluded, raw, store=ctx.artifact_store)
    assert checked["independent_scientific_check"]["diagnosed"] == 1
    id_field, code_field = ("extraction_code_id", "code") if language == "python" else ("sql_id", "sql")
    record = ctx.artifact_store.require(dataset.content["provenance"][id_field])
    assert checked["code_sha256"] == hashlib.sha256(record.content[code_field].encode()).hexdigest()
    altered = ctx.artifact_store.snapshot()
    altered["files"][record.id]["content"]["content"][code_field] += " changed"
    with pytest.raises(AssertionError):
        verify_files(dataset, plan, excluded, raw, store=type(ctx.artifact_store)(altered))


@pytest.mark.parametrize("eligible_only", [False, True])
def test_operator_rejects_other_scientific_cohort(operator_sources, eligible_only):
    from scripts.smoke_nhanes_mcp_extraction_real import verify_files
    ctx, registry, raw, draft = operator_sources
    excluded = SOURCE + "::DEMO_J::RIAGENDR"
    filtered = dict(draft, filters=[dict(value_constraints=[
        dict(field("DEMO_J", "RIDAGEYR"), operator=">=", value=20),
        dict(field("DIQ_J", "DIQ010"), operator="IN", values=[1, 2, 3])])])
    _, plan = _approve_native(ctx, registry, filtered if eligible_only else draft)
    dataset = _extract_native(ctx, registry, plan)
    check = verify_files(dataset, plan, excluded, raw, store=ctx.artifact_store)
    domain = "eligible_adults" if eligible_only else "full_interview_sample"
    assert check["independent_scientific_check"]["domain"] == domain

    _, other_plan = _approve_native(ctx, registry, draft if eligible_only else filtered)
    other = _extract_native(ctx, registry, other_plan)
    other_frame = pd.read_parquet(other.content["path"])
    assert other_frame.SEQN.tolist() == ([1, 2, 3, 4] if eligible_only else [2, 3])
    other_frame.to_parquet(dataset.content["path"], index=False)
    with pytest.raises(AssertionError):
        verify_files(dataset, plan, excluded, raw, store=ctx.artifact_store)


def test_operator_rejects_changed_optional_value(operator_sources):
    from scripts.smoke_nhanes_mcp_extraction_real import verify_files
    ctx, registry, raw, draft = operator_sources
    _, plan = _approve_native(ctx, registry, draft)
    dataset = _extract_native(ctx, registry, plan)
    path = dataset.content["path"]
    frame = pd.read_parquet(path)
    assert frame.loc[0, "original_code"] == "01"
    frame.loc[0, "original_code"] = "1"
    frame.to_parquet(path, index=False)
    with pytest.raises(AssertionError):
        verify_files(dataset, plan, SOURCE + "::DEMO_J::RIAGENDR", raw, store=ctx.artifact_store)


def test_concurrent_discovery_repairs_one_codebook(tmp_path, monkeypatch):
    from concurrent.futures import ThreadPoolExecutor
    monkeypatch.setenv("NHANES_MCP_CACHE", str(tmp_path))
    from epi_agent.nhanes_mcp import server
    monkeypatch.setattr(server.catalog, "CACHE", tmp_path)
    folder = tmp_path / CYCLE
    folder.mkdir()
    html = folder / "DEMO_J.htm"
    html.write_bytes(b"invalid")
    valid = b"<dl><dt>Variable Name:</dt><dd>SEQN</dd></dl>"
    downloads = []

    def download(urls):
        assert urls[0].endswith("DEMO_J.htm")
        downloads.append(urls[0])
        return valid, urls[0]

    monkeypatch.setattr(server.catalog, "_get", download)
    with ThreadPoolExecutor(max_workers=4) as pool:
        futures = [pool.submit(server.table_codebook, CYCLE, "DEMO_J") for _ in range(4)]
        books = [future.result(timeout=10) for future in futures]
    assert len(downloads) == 1
    assert {book["sha256"] for book in books} == {hashlib.sha256(valid).hexdigest()}
    assert html.read_bytes() == valid
