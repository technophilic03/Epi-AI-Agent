from pathlib import Path
import hashlib
import json
import pytest

from epi_agent.artifacts import DatasetPlan
from epi_agent.nhanes_mcp.transform import compile_plan
from epi_agent.protocol import ToolExecutionError


def test_changed_second_codebook_blocks_first_xpt_acquisition(tmp_path, monkeypatch):
    monkeypatch.setenv("NHANES_MCP_CACHE", str(tmp_path))
    from epi_agent.nhanes_mcp import server
    cycle = "2017-2018"
    books = tmp_path / cycle
    books.mkdir()
    tables = {}
    for table in ["DEMO_J", "DIQ_J"]:
        path = books / f"{table}.htm"
        path.write_text("<dl><dt>Variable Name:</dt><dd>SEQN</dd><dt>SAS Label:</dt><dd>Identifier</dd></dl>")
        tables[table] = {"columns": ["SEQN"], "codebook_sha256": hashlib.sha256(path.read_bytes()).hexdigest()}
    (tmp_path / "approved.json").write_text(json.dumps({"cycle": cycle, "tables": tables}))
    (books / "DIQ_J.htm").write_text((books / "DIQ_J.htm").read_text() + "changed after approval")
    monkeypatch.setattr(server.catalog, "CACHE", tmp_path)
    monkeypatch.setenv("EPI_NHANES_JOB", str(tmp_path))
    source_snapshot = server._source_snapshot

    def guard_participant_snapshot(table, cycle, extension):
        if extension == "xpt":
            pytest.fail("acquired data against drifted approval")
        return source_snapshot(table, cycle, extension)

    monkeypatch.setattr(server, "_source_snapshot", guard_participant_snapshot)
    with pytest.raises(ValueError, match="Reviewed DIQ_J codebook changed"):
        server.export_source("DEMO_J")


def test_transform_rejects_invalid_output_filter_and_reduction():
    source = "blackswan-2017-2018"
    table = "DEMO_J"
    def field(c):
        return {"source": source, "table": table, "column": c}
    raw = dict(study_id="nhanes-2017-2018", goal="Adults", required_fields=[field("SEQN")],
               concepts=[dict(concept_id="age", label="Age", fields=[field("RIDAGEYR")])])
    books = {table: {"fields": {"SEQN": {}, "RIDAGEYR": {}}}}
    for change in [
        {"required_fields": [{**field("SEQN"), "output_column": "RIDAGEYR"}]},
        {"filters": [{"description": "Age cutoff", "predicate": "RIDAGEYR < 6"}]},
        {"reductions": [{"source": source, "table": table, "strategy": "arbitrary", "group_by": [field("SEQN")]}]},
        {"operations": [{"name": "join", "left_table": table, "right_table": "DEMO_I", "source": "blackswan-2015-2016",
                         "key_pairs": [{"left_column": "SEQN", "right_column": "SEQN"}]}]},
    ]:
        with pytest.raises(ToolExecutionError):
            compile_plan(DatasetPlan.model_validate({**raw, **change}), source, books)



def test_reviewed_or_predicate_preserves_never_smokers_with_structural_nulls():
    import duckdb
    import pandas as pd
    source, table = "blackswan-2017-2018", "SMQ_J"
    def field(c):
        return {"source": source, "table": table, "column": c}
    smoke = ["SMQ020", "SMQ040"]
    cols = ["SEQN", *smoke]
    predicate = "(SMQ_J.SMQ020 = 1 AND SMQ_J.SMQ040 IN (1, 2)) OR (SMQ_J.SMQ020 = 2 AND SMQ_J.SMQ040 IS NULL)"
    raw = dict(study_id="nhanes-2017-2018", goal="Current and never smokers", required_fields=[field("SEQN")],
               concepts=[dict(concept_id="smoking", label="Smoking", fields=[field("SMQ020")])],
               filters=[{"description": "Current or never", "predicate": predicate, "referenced_columns": [field(c) for c in smoke]}])
    books = {table: {"fields": {c: {} for c in cols}}}
    plan = DatasetPlan.model_validate(raw)
    sql, _, _ = compile_plan(plan, source, books)
    with duckdb.connect() as conn:
        conn.register(table, pd.DataFrame([[1, 1, 1], [2, 1, 3], [3, 2, None]], columns=cols))
        assert list(conn.execute(sql).fetchdf()["SEQN"]) == [1, 3]
    for bad in ["SMQ020 IN (SELECT SEQN FROM SMQ_J)", "random() > 0", "SMQ020 = 1", "other.SMQ020 = 2 OR SMQ040 IS NULL"]:
        raw["filters"][0]["predicate"] = bad
        with pytest.raises(ToolExecutionError):
            compile_plan(DatasetPlan.model_validate(raw), source, books)


@pytest.mark.parametrize("roles", [None, ["linkage"], ["requested"]], ids=["default", "linkage", "requested"])
@pytest.mark.parametrize("table", ["DEMO_J", "DIQ_J"], ids=["anchor", "joined"])
def test_duplicate_participant_identifier_cannot_be_saved_for_review(tmp_path, roles, table):
    from epi_agent.db_rag.tools import build_db_rag_tool_registry
    from test_nhanes_mcp_extraction import context, STUDY

    ctx = context(tmp_path)
    source = "blackswan-2017-2018"

    def field(table, column, **extra):
        return dict(source=source, table=table, column=column, **extra)

    for book_table, columns in {"DEMO_J": ["SEQN"], "DIQ_J": ["SEQN", "DIQ010"]}.items():
        ctx.artifact_store.save_artifact(
            kind="nhanes_codebook",
            content={
                "cycle": "2017-2018",
                "table": book_table,
                "fields": {column: {} for column in columns},
            },
            provenance={"study_id": STUDY},
        )
    duplicate = field(table, "SEQN", output_column="duplicate_id")
    if roles is not None:
        duplicate["roles"] = roles
    plan = dict(
        study_id=STUDY,
        goal="Diabetes diagnosis",
        required_fields=[field("DEMO_J", "SEQN")],
        concepts=[
            dict(concept_id="diagnosis", label="Diagnosis", fields=[field("DIQ_J", "DIQ010"), duplicate]),
        ],
        operations=[
            dict(
                name="join",
                source=source,
                left_table="DEMO_J",
                right_table="DIQ_J",
                join_type="inner",
                key_pairs=[dict(left_column="SEQN", right_column="SEQN")],
                field_refs=[field("DEMO_J", "SEQN"), field("DIQ_J", "SEQN")],
            ),
        ],
    )
    registry = build_db_rag_tool_registry(studies=ctx.studies)
    with pytest.raises(ToolExecutionError, match=r"SEQN.*required_fields.*join keys.*operations") as exc:
        registry.invoke("dbrag-save_dataset_plan", {"plan": plan}, context=ctx)
    assert exc.value.code == "NHANES_PLAN_UNSUPPORTED"
    assert exc.value.recoverable
    assert not ctx.artifact_store.list_artifacts(kind="dataset_plan")


@pytest.mark.parametrize("with_filter", [False, True])
def test_operation_predicate_never_silently_disappears(with_filter):
    source, t = "blackswan-2017-2018", "DEMO_J"
    def field(c):
        return dict(source=source, table=t, column=c)
    plan = DatasetPlan(study_id="nhanes-2017-2018", goal="Adults", required_fields=[field("SEQN")],
        concepts=[dict(concept_id="age", label="Age", fields=[field("RIDAGEYR")])],
        operations=[dict(name="filter", predicate="RIDAGEYR >= 20", field_refs=[field("RIDAGEYR")])],
        filters=[dict(description="Different threshold", value_constraints=[dict(field("RIDAGEYR"), operator=">=", value=65)])] if with_filter else [])
    with pytest.raises(ToolExecutionError):
        compile_plan(plan, source, {t: {"fields": {"SEQN": {}, "RIDAGEYR": {}}}})


@pytest.mark.parametrize("clause", [
    {"value_constraints": [{"operator": "<>", "value": 999}]},
    {"value_constraints": [{"operator": "NOT IN", "values": [7, 999]}]},
    {"predicate": "DIQ010 != 999"},
    {"predicate": "DIQ010 NOT IN (999)"},
])
def test_exclusion_values_use_the_cdc_codebook(clause):
    source, t = "blackswan-2017-2018", "DIQ_J"
    def field(c):
        return dict(source=source, table=t, column=c)
    filtered = dict(clause)
    if "predicate" in clause:
        filtered["referenced_columns"] = [field("DIQ010")]
    else:
        filtered["value_constraints"] = [{**field("DIQ010"), **clause["value_constraints"][0]}]
    plan = DatasetPlan(study_id="nhanes-2017-2018", goal="Diabetes", required_fields=[field("SEQN")],
        concepts=[dict(concept_id="diabetes", label="Diabetes", fields=[field("DIQ010")])], filters=[filtered])
    books = {t: {"fields": {"SEQN": {}, "DIQ010": {"values": [{"code": v} for v in ["1","2","3","7","9","."]]}}}}
    with pytest.raises(ToolExecutionError):
        compile_plan(plan, source, books)


@pytest.mark.parametrize("column", ["RXDUSE", "RXDDRUG"])
def test_reject_ambiguous_outer_filters_on_reduced_sources(column):
    source, t = "blackswan-2017-2018", "RXQ_RX_J"
    def field(c):
        return dict(source=source, table=t, column=c)
    rx = field("RXDDRUG")
    plan = DatasetPlan(study_id="nhanes-2017-2018", goal="Rx", required_fields=[field("SEQN")],
        concepts=[dict(concept_id="rx", label="Rx", fields=[rx])],
        reductions=[dict(source=source, table=t, group_by=[field("SEQN")], strategy="any_match",
            filters=[dict(value_constraints=[dict(rx, operator="=", value="ATORVASTATIN")])])],
        filters=[dict(value_constraints=[dict(field(column), operator="=", value=1)])])
    with pytest.raises(ToolExecutionError, match="reduced"):
        compile_plan(plan, source, {t: {"fields": {c: {} for c in ["SEQN", "RXDUSE", "RXDDRUG"]}}})


def test_any_match_review_explains_missing_and_absent_participants(tmp_path, monkeypatch):
    import duckdb
    import pandas as pd
    from epi_agent.db_rag.reviews import _nhanes_review_details
    from epi_agent.nhanes_mcp import workflow
    from test_nhanes_mcp_extraction import context, STUDY
    ctx = context(tmp_path)
    source = "blackswan-2017-2018"
    def ref(table, column):
        return dict(source=source, table=table, column=column)
    rx = ref("RXQ_RX_J","RXDDRUG")
    plan = DatasetPlan(study_id=STUDY, goal="Rx", source_codebooks={"RXQ_RX_J": "book"},
        required_fields=[ref("DEMO_J", "SEQN")], concepts=[dict(concept_id="rx", label="Rx", fields=[rx])],
        reductions=[dict(source=source, table="RXQ_RX_J", group_by=[ref("RXQ_RX_J", "SEQN")], strategy="any_match",
            filters=[dict(value_constraints=[dict(rx, operator="=", value="A")])])],
        operations=[dict(name="join", source=source, left_table="DEMO_J", right_table="RXQ_RX_J", join_type="left",
            key_pairs=[dict(left_column="SEQN", right_column="SEQN")])])
    books = {"DEMO_J":{"fields":{"SEQN":{}}}, "RXQ_RX_J":{"fields":{"SEQN":{}, "RXDDRUG":{}}}}
    monkeypatch.setattr(workflow, "bind_codebooks", lambda *_: (plan, books))
    sql, _, _ = compile_plan(plan, source, books)
    with duckdb.connect() as connection:
        connection.register("DEMO_J", pd.DataFrame({"SEQN": [1,2,3,4]}))
        connection.register("RXQ_RX_J", pd.DataFrame({"SEQN": [1,2,3], "RXDDRUG": ["A","B",None]}))
        rows = dict(connection.execute(sql).fetchall())
    assert rows == {1: 1, 2: 0, 3: 0, 4: None}
    text = _nhanes_review_details(plan, ctx)
    assert "missing" in text and "no source record" in text


def test_early_cycle_uses_only_exact_codebook_and_xpt(tmp_path, monkeypatch):
    import pandas as pd
    import pyreadstat
    monkeypatch.setenv("NHANES_MCP_CACHE", str(tmp_path))
    from epi_agent.nhanes_mcp import server
    cycle = "1999-2000"
    cache = tmp_path / cycle
    cache.mkdir()
    raw = tmp_path / "raw"
    raw.mkdir()
    monkeypatch.setattr(server.catalog, "CACHE", tmp_path)
    monkeypatch.setattr(server.catalog, "LOCAL_DATA", str(raw))
    monkeypatch.setenv("EPI_NHANES_JOB", str(tmp_path))
    for table, var in [("SSCMV", "BASE"), ("SSCMV_A", "SUFFIXED")]:
        (cache / f"{table}.htm").write_text(f"<dl><dt>Variable Name:</dt><dd>{var}</dd><dt>SAS Label:</dt><dd>{var}</dd></dl>")
        pyreadstat.write_xport(pd.DataFrame({var: [1.]}), raw / f"{table}.XPT", file_format_version=5)
    seen = []
    reader = pyreadstat.read_xport
    def trace(path, *args, **kwargs):
        seen.append(Path(path).name)
        return reader(path, *args, **kwargs)
    monkeypatch.setattr(pyreadstat, "read_xport", trace)
    book = server.table_codebook(cycle, "SSCMV_A")
    assert list(book["fields"]) == ["SUFFIXED"]
    (tmp_path / "approved.json").write_text(json.dumps({"cycle":cycle, "tables":{"SSCMV_A":{"columns":["SUFFIXED"],"codebook_sha256":book["sha256"]}}}))
    exported = server.export_source("SSCMV_A")
    assert [name.upper() for name in seen] == ["SSCMV_A.XPT"]
    assert exported["acquisition"]["kind"] == "operator_file"
    assert "url" not in exported["acquisition"]
    assert exported["canonical_url"].endswith("/SSCMV_A.xpt")


@pytest.mark.parametrize("location", ["join", "filter", "constraint", "reference"])
def test_unimplemented_semantic_extras_fail_preapproval(location):
    source = "blackswan-2017-2018"
    def ref(t, c):
        return dict(source=source, table=t, column=c)
    diagnosis = ref("DIQ_J", "DIQ010")
    join = dict(name="join", source=source, left_table="DEMO_J", right_table="DIQ_J", join_type="inner",
                key_pairs=[dict(left_column="SEQN", right_column="SEQN")])
    rule = dict(description="Diabetes", value_constraints=[dict(diagnosis, operator="=", value=1)])
    if location == "join":
        join.update(field_refs=[diagnosis], predicate="DIQ_J.DIQ010 = 1", description="Only matching diagnosed participants")
    elif location == "filter":
        rule["or_conditions"] = [dict(diagnosis, operator="=", value=2)]
    elif location == "constraint":
        rule["value_constraints"][0]["negate"] = True
    else:
        rule = dict(description="Diabetes", predicate="DIQ010 = 1", referenced_columns=[dict(diagnosis, transform="NOT")])
    plan = DatasetPlan(study_id="nhanes-2017-2018", goal="Diagnosis", required_fields=[ref("DEMO_J", "SEQN")],
        concepts=[dict(concept_id="diabetes", label="Diabetes", fields=[diagnosis])],
        operations=[join], filters=[] if location == "join" else [rule])
    books = {"DEMO_J":{"fields":{"SEQN":{}}}, "DIQ_J":{"fields":{"SEQN":{}, "DIQ010":{}}}}
    with pytest.raises(ToolExecutionError):
        compile_plan(plan, source, books)


@pytest.mark.parametrize("replace_html", [True, False])
def test_hash_and_parser_see_identical_bytes_when_source_is_replaced(tmp_path, monkeypatch, replace_html):
    import pandas as pd
    import pyreadstat
    monkeypatch.setenv("NHANES_MCP_CACHE", str(tmp_path))
    from epi_agent.nhanes_mcp import server
    cycle, t = "2017-2018", "DEMO_J"
    cached = tmp_path / cycle
    cached.mkdir()
    raw = tmp_path / "raw"
    raw.mkdir()
    book = cached / f"{t}.htm"
    text = "<dl><dt>Variable Name:</dt><dd>SEQN</dd><dt>SAS Label:</dt><dd>Participant</dd></dl>"
    book.write_text(text)
    old_hash = hashlib.sha256(book.read_bytes()).hexdigest()
    xpt = raw / f"{t}.XPT"
    pyreadstat.write_xport(pd.DataFrame({"SEQN":[1.]}), xpt, file_format_version=5)
    old_raw = hashlib.sha256(xpt.read_bytes()).hexdigest()
    new = raw / "new.XPT"
    pyreadstat.write_xport(pd.DataFrame({"SEQN":[2.]}), new, file_format_version=5)
    (tmp_path / "approved.json").write_text(json.dumps({"cycle": cycle, "tables": {t:
        {"columns":["SEQN"], "codebook_sha256":old_hash}}}))
    monkeypatch.setattr(server.catalog, "CACHE", tmp_path)
    monkeypatch.setattr(server.catalog, "LOCAL_DATA", str(raw))
    monkeypatch.setenv("EPI_NHANES_JOB", str(tmp_path))
    if replace_html:
        actual = server.table_codebook
        def replace_then_parse(cycle, table):
            book.write_text(text.replace("Participant", "Replaced metadata"))
            return actual(cycle, table)
        monkeypatch.setattr(server, "table_codebook", replace_then_parse)
        monkeypatch.setattr(pyreadstat, "read_xport", lambda *_: pytest.fail("Read XPT against changed metadata"))
        with pytest.raises(ValueError, match="codebook changed"):
            server.export_source(t)
    else:
        reader = pyreadstat.read_xport
        def parse_then_replace(*args, **kwargs):
            result = reader(*args, **kwargs)
            new.replace(xpt)
            return result
        monkeypatch.setattr(pyreadstat, "read_xport", parse_then_replace)
        source = server.export_source(t)
        assert pd.read_parquet(tmp_path / f"{t}.parquet").SEQN.tolist() == [1]
        assert source["xpt_sha256"] == old_raw


@pytest.mark.parametrize("location", ["key_pairs","field_refs"])
def test_nested_join_terms_survive_validation_or_fail_closed(location):
    from pydantic import ValidationError
    source="blackswan-2017-2018"
    def ref(t, c):
        return dict(source=source,table=t,column=c)
    op=dict(name="join", source=source, left_table="DEMO_J", right_table="DIQ_J", join_type="inner",
            key_pairs=[dict(left_column="SEQN",right_column="SEQN")],field_refs=[ref("DEMO_J","SEQN")])
    op[location][0]["predicate"]="DIQ010=1"
    with pytest.raises((ToolExecutionError,ValidationError)):
        plan=DatasetPlan(study_id="nhanes-2017-2018",goal="Study",required_fields=[ref("DEMO_J","SEQN")],
            concepts=[dict(concept_id="diabetes",label="Diabetes", fields=[ref("DIQ_J","DIQ010")])],operations=[op])
        compile_plan(plan,source,{"DEMO_J":{"fields":{"SEQN":{}}},"DIQ_J":{"fields":{"SEQN":{},"DIQ010":{}}}})
