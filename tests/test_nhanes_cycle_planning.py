import hashlib
import json
from copy import deepcopy

import pandas as pd
import pytest

from epi_agent.nhanes_mcp import provider
from epi_agent.db_rag.tools import build_db_rag_tool_registry
from epi_agent.protocol import ToolExecutionError
from epi_agent.studies import StudyRegistry
from test_nhanes_python_extraction import _approve_native, _extract_native, context, exporter
from test_nhanes_mcp_workflow import review


@pytest.mark.parametrize("settings", [{"EPI_NHANES_MCP_ONLY":"1"}, {"EPI_NHANES_MCP_CYCLES":"all"}])
def test_empty_registry_exposes_pinned_cycles(settings, tmp_path, monkeypatch):
    monkeypatch.setenv('NHANES_MCP_CACHE', str(tmp_path / 'cache'))
    from integrations.nhanes_mcp.vendor.nhanes_mcp.catalog import CYCLES
    studies = provider.bind_studies(StudyRegistry(), settings)
    assert {s.study_id for s in studies.values} == {"nhanes-" + c for c in CYCLES} | {"nhanes-multi-cycle"}


@pytest.mark.parametrize("scenario", ["valid", "age_only", "overlap", "missing", "extra_table", "extra_column"])
def test_pool_review_and_execute(tmp_path, monkeypatch, scenario):
    cycles = ["2017-2018", "2017-2020" if scenario == "overlap" else "2021-2023"]
    tables = ["DEMO_J", "P_DEMO" if scenario == "overlap" else "DEMO_L"]
    ctx = context(tmp_path, ",".join(cycles))
    registry = build_db_rag_tool_registry(studies=ctx.studies)
    invoke = lambda name, **args: registry.invoke(name, args, context=ctx)
    study, source = "nhanes-multi-cycle", "blackswan-multi-cycle"
    frames = {(c,t): pd.DataFrame({"SEQN":[1,2], v:[19, 24+i], "WT":[2.,4.], "STR":[1,2], "UNUSED":[1,2]}) for i,(c,t,v) in
              enumerate(zip(cycles,tables,["AGE", "AGE_NEW"]))}
    exports = []
    run_fixture = exporter(frames, exports)
    hashes = {cycle: {table: hashlib.sha256(f"{cycle}/{table}".encode()).hexdigest()}
              for cycle, table in zip(cycles, tables)}

    def cycle_session(bound_source, calls, job=None):
        if job is not None:
            assert json.loads((job / "approved.json").read_text())["cycle_codebooks"] == hashes
        rows = run_fixture(bound_source, calls, job)
        for row in rows:
            row["sha256" if job is None else "codebook_sha256"] = hashes[row["cycle"]][row["table"]]
        return rows

    monkeypatch.setattr(provider, "run_session", cycle_session)
    mapping = []
    for i,(cycle,table) in enumerate(zip(cycles,tables)):
        invoke("nhanes-codebooks", study_id=study, cycle=cycle, tables=[table])
        age = ["AGE", "ABSENT" if scenario=="missing" else "AGE_NEW"][i]
        mapping.append(dict(cycle=cycle, tables={"DEMO": {"table": table, "columns":{"SEQN":"SEQN","AGE":age,"WT":"WT","STR":"STR"},
                                                          "compatibility":"Identical age in completed years."}}))
    assert not exports
    def field(c):
        return {"table":"DEMO","column":c,"source":source}
    raw = dict(study_id=study, goal="Compare ages across releases", required_fields=[field("SEQN")],
               concepts=[dict(concept_id="age",label="Age",fields=[dict(field("AGE"), output_column="age_years"),field("WT"),field("STR")])], cycle_mappings=mapping,
               pool_derivations=[dict(kind="scaled_weight",input_column="WT",output_column="WT_POOL",
                                      factors={c:0.5 for c in cycles}),
                                 dict(kind="cycle_stratum",input_column="STR",output_column="STR_POOL")])
    if scenario == "extra_table":
        mapping[0]["tables"]["OTHER"] = {"table": "UNINSPECTED_J", "columns": {"SEQN": "SEQN", "FAKE": "FAKE"},
                                          "compatibility": "Never inspected"}
    if scenario == "extra_column":
        mapping[0]["tables"]["DEMO"]["columns"]["UNUSED"] = "UNUSED"
    if scenario in {"overlap", "missing", "extra_table", "extra_column"}:
        with pytest.raises(ToolExecutionError, match="overlap|ABSENT|OTHER|UNUSED"):
            invoke("dbrag-save_dataset_plan", plan=raw)
        assert not exports
        return
    draft = invoke("dbrag-save_dataset_plan", plan=raw).artifacts[0]
    invoke("dbrag-validate_dataset_plan", plan_id=draft.id, plan_version=draft.version)
    selected = ("AGE",) if scenario == "age_only" else ("AGE", "WT", "STR")
    shown, decision = review(ctx, registry, "dbrag-request_dataset_plan_review", {"plan_id":draft.id,"version":draft.version},
                             {"action":"approve","selected_column_keys":[source+"::DEMO::"+col for col in selected]})
    details = shown["view"]["technical_details"]
    assert all(t in details for t in tables)
    assert "AGE_NEW" in details and "design" in details.lower()
    approved = ctx.artifact_store.require(decision["refs"][0])
    dataset = ctx.artifact_store.require(invoke("nhanes-extract",plan_id=approved.id,plan_version=approved.version).artifacts[0])
    expected = pd.DataFrame({"CYCLE":[*([cycles[0]]*2), *([cycles[1]]*2)], "SEQN":[1,2,1,2], "age_years":[19,24,19,25],"WT":[2.,4.]*2,"STR":[1,2]*2,
                             "WT_POOL":[1.,2.]*2,"STR_POOL":[c+"|"+i for c in cycles for i in ("1","2")]})
    if scenario == "age_only":
        assert approved.content.get("pool_derivations", []) == []
        expected = expected[["CYCLE", "SEQN", "age_years"]]
        assert all(set(columns) == {"SEQN", age} for (_, _, columns), age in zip(exports, ["AGE", "AGE_NEW"]))
    pd.testing.assert_frame_equal(pd.read_parquet(dataset.content["path"]), expected, check_dtype=False)
    mappings = approved.content["cycle_mappings"]
    sources = dataset.content["provenance"]["nhanes_mcp"]
    assert sources["cycle_mappings"] == mappings
    assert set(sources["codebooks"]) == {f"{cycle}/{table}" for cycle, table in zip(cycles, tables)}
    for mapping, (cycle, table, columns), export, call in zip(mappings, exports, sources["sources"], sources["calls"], strict=True):
        assert mapping["cycle"] == export["cycle"] == call["cycle"] == cycle
        physical = mapping["tables"]["DEMO"]
        assert physical["table"] == export["table"] == call["arguments"]["table"] == table
        assert sorted(physical["columns"].values()) == sorted(columns) == export["columns"]
        book = ctx.artifact_store.require(sources["codebooks"][f"{cycle}/{table}"])
        assert export["codebook_sha256"] == book.content["sha256"] == hashes[cycle][table]
    checkpoint, _ = review(ctx, registry, "dbrag-request_dataset_review",
                           {"dataset_id": dataset.id, "dataset_version": dataset.version}, {"action": "approve"})
    columns = checkpoint["view"]["columns"]
    assert [col["column"] for col in columns] == list(expected.columns)
    assert "release" in columns[0]["description"].lower()
    if scenario == "valid":
        assert "WT" in columns[-2]["description"] and "0.5" in columns[-2]["description"]
        assert "STR" in columns[-1]["description"]
    assert dataset.content["provenance"]["grain_columns"] == ["CYCLE","SEQN"]



def test_search_in_pooled_study_binds_selected_release_without_rows(tmp_path,monkeypatch):
    ctx = context(tmp_path, "2015-2016,2017-2018")
    seen = []
    def search(source, calls, job=None):
        assert job is None
        name, args = calls[0]
        assert name == "search_variables"
        seen.append((source.cycle,args["cycle"]))
        return [dict(cycle=source.cycle,hits={"age":[dict(table="DEMO_I",column="RIDAGEYR",label="Age",description="Age in years")]})]
    monkeypatch.setattr(provider,"run_session",search)
    result = build_db_rag_tool_registry(studies=ctx.studies).invoke("nhanes-search",{
        "study_id":"nhanes-multi-cycle","cycle":"2015-2016","queries":["age"]},context=ctx)
    assert seen == [("2015-2016","2015-2016")]
    assert ctx.artifact_store.require(result.artifacts[0]).content["cycle"] == "2015-2016"


@pytest.fixture
def pooled_demographics_plan(tmp_path, monkeypatch, request):
    releases = {"2015-2016": "DEMO_I", "2017-2018": "DEMO_J"}
    ctx = context(tmp_path, ",".join(releases))
    registry = build_db_rag_tool_registry(studies=ctx.studies)
    study, source, logical = "nhanes-multi-cycle", "blackswan-multi-cycle", "demographics"
    physical_sex = getattr(request, "param", "RIAGENDR")
    frames = {
        (cycle, table): pd.DataFrame({
            "SEQN": [1, 2, 3],
            "RIDAGEYR": [19, 20 + index, 80],
            physical_sex: [2, 1 + index, 2 - index],
        })
        for index, (cycle, table) in enumerate(releases.items())
    }
    exports = []
    monkeypatch.setattr(provider, "run_session", exporter(frames, exports))
    mappings = []
    for (cycle, table), frame in frames.items():
        registry.invoke("nhanes-codebooks", {"study_id": study, "cycle": cycle, "tables": [table]}, context=ctx)
        columns = {column: column for column in frame}
        columns["RIAGENDR"] = columns.pop(physical_sex)
        mappings.append({"cycle": cycle, "tables": {logical: {
            "table": table, "columns": columns,
            "compatibility": "Same participant key, age in years and original sex coding.",
        }}})

    def field(column):
        return {"source": source, "table": logical, "column": column}

    raw = {
        "study_id": study,
        "goal": "Pool adults with release, participant ID, original age and original sex code",
        "row_definition": "One row per (CYCLE, SEQN), age 20 years or older",
        "required_fields": [field("SEQN")],
        "concepts": [
            {"concept_id": "age", "label": "Original age", "fields": [field("RIDAGEYR")]},
            {"concept_id": "sex", "label": "Original sex code", "fields": [field("RIAGENDR")]},
        ],
        "cycle_mappings": mappings,
        "filters": [{"description": "Age 20 or older", "value_constraints": [
            {**field("RIDAGEYR"), "operator": ">=", "value": 20},
        ]}],
    }
    return ctx, registry, raw, exports, frames


@pytest.mark.parametrize("placement", [
    "concept", "concept_and_mapping", "required", "logical", "physical", "filter", "output_alias",
])
def test_pooled_save_explains_generated_cycle_misuse(pooled_demographics_plan, placement):
    ctx, registry, raw, exports, _ = pooled_demographics_plan
    field = {**raw["required_fields"][0], "column": "CYCLE"}
    if placement in {"concept", "concept_and_mapping"}:
        raw["concepts"][:0] = [
            {"concept_id": "release", "label": "Release", "fields": [{**field, "output_column": "CYCLE"}]},
            {"concept_id": "id", "label": "Participant ID", "fields": [raw["required_fields"][0]]},
        ]
    if placement == "required":
        raw["required_fields"].append(field)
    if placement == "output_alias":
        raw["concepts"][1]["fields"][0]["output_column"] = "CYCLE"
    if placement == "filter":
        raw["filters"][0]["value_constraints"].append(
            {"table": field["table"], "column": "CYCLE", "operator": "=", "value": "2015-2016"}
        )
    for mapping in raw["cycle_mappings"]:
        columns = mapping["tables"]["demographics"]["columns"]
        if placement == "concept_and_mapping":
            columns["CYCLE"] = "CYCLE"
        elif placement == "logical":
            columns["CYCLE"] = columns.pop("RIDAGEYR")
        elif placement == "physical":
            columns["RIDAGEYR"] = "CYCLE"

    submitted = deepcopy(raw)
    state = ctx.artifact_store.snapshot()
    with pytest.raises(ToolExecutionError, match="CYCLE is generated automatically") as rejected:
        registry.invoke("dbrag-save_dataset_plan", {"plan": raw}, context=ctx)
    assert rejected.value.code == "NHANES_PLAN_UNSUPPORTED" and rejected.value.recoverable
    instruction = rejected.value.details["instruction"]
    assert all(name in instruction for name in ("concepts", "required_fields", "cycle_mappings", "output"))
    assert "Preserve the requested cohort" in instruction
    assert raw == submitted and ctx.artifact_store.snapshot() == state and not exports


def test_pooled_demographics_returns_cycle_from_each_approved_release(pooled_demographics_plan):
    ctx, registry, raw, exports, frames = pooled_demographics_plan
    shown, approved = _approve_native(ctx, registry, raw)
    assert "Output grain is CYCLE and the selected participant ID" in shown["view"]["technical_details"]
    assert approved.status == "approved" and not exports
    assert approved.content["cycle_mappings"] == raw["cycle_mappings"]
    dataset = _extract_native(ctx, registry, approved)
    expected = pd.concat([
        frame.loc[frame["RIDAGEYR"].ge(20)].assign(CYCLE=cycle)[["CYCLE", "SEQN", "RIDAGEYR", "RIAGENDR"]]
        for (cycle, _), frame in frames.items()
    ], ignore_index=True)
    pd.testing.assert_frame_equal(pd.read_parquet(dataset.content["path"]), expected, check_dtype=False)
    assert dataset.content["provenance"]["grain_columns"] == ["CYCLE", "SEQN"]
    assert exports == [(cycle, table, ["RIAGENDR", "RIDAGEYR", "SEQN"]) for cycle, table in frames]


@pytest.mark.parametrize(
    ("pooled_demographics_plan", "logical_column", "physical_column"),
    [("RIAGENDR", "CYCLE", "RIAGENDR"), ("CYCLE", "recorded_sex", "CYCLE")],
    indirect=["pooled_demographics_plan"],
    ids=["logical-cycle", "physical-cycle"],
)
def test_pooled_scientific_cycle_saves_extracts_and_replays(
    pooled_demographics_plan, logical_column, physical_column, monkeypatch,
):
    ctx, registry, raw, exports, frames = pooled_demographics_plan
    field = raw["concepts"][1]["fields"][0]
    field.update(column=logical_column, output_column="reported_value")
    raw["filters"][0]["value_constraints"].append({
        "source": field["source"], "table": field["table"], "column": logical_column, "operator": "=", "value": 2,
    })
    for release in raw["cycle_mappings"]:
        columns = release["tables"]["demographics"]["columns"]
        columns[logical_column] = columns.pop("RIAGENDR")

    _, approved = _approve_native(ctx, registry, raw)
    assert approved.status == "approved" and not exports
    assert approved.content["cycle_mappings"] == raw["cycle_mappings"]
    args = {"plan_id": approved.id, "plan_version": approved.version}
    original = registry.invoke("nhanes-extract", args, context=ctx)
    assert original.message.startswith("Executed Python preparation dataset_id=")
    dataset = ctx.artifact_store.require(original.artifacts[0])
    expected = pd.concat([
        frame.loc[frame["RIDAGEYR"].ge(20) & frame[physical_column].eq(2)]
        .assign(reported_value=lambda rows: rows[physical_column], CYCLE=cycle)
        .loc[:, ["CYCLE", "SEQN", "RIDAGEYR", "reported_value"]]
        for (cycle, _), frame in frames.items()
    ], ignore_index=True)
    pd.testing.assert_frame_equal(pd.read_parquet(dataset.content["path"]), expected, check_dtype=False)
    assert exports == [(cycle, table, sorted(frame.columns)) for (cycle, table), frame in frames.items()]

    receipt, = (ctx.thread_storage.root / "nhanes-jobs").glob("*.json")
    recorded = receipt.read_bytes()

    def forbid_acquisition(*args, **kwargs):
        pytest.fail("Exact committed-result replay acquired a participant source")

    monkeypatch.setattr(provider, "run_session", forbid_acquisition)
    replay = registry.invoke("nhanes-extract", args, context=ctx)
    assert replay.message.startswith("Reused Python preparation dataset_id=")
    assert replay.artifacts == original.artifacts
    assert receipt.read_bytes() == recorded
    assert ctx.artifact_store.require(replay.artifacts[0]) == dataset


@pytest.fixture
def pooled_bmi_plan(tmp_path, monkeypatch):
    study = "nhanes-multi-cycle"
    source = "blackswan-multi-cycle"
    ctx = context(tmp_path, "2015-2016,2017-2018")
    registry = build_db_rag_tool_registry(studies=ctx.studies)
    frames, mappings, exports = {}, [], []
    for cycle, suffix in [("2015-2016", "I"), ("2017-2018", "J")]:
        demo, bmx = "DEMO_" + suffix, "BMX_" + suffix
        frames[cycle, demo] = pd.DataFrame({"SEQN": [1, 2, 3, 4], "RIDAGEYR": [39, 40, 75, 42],
                                            "RIAGENDR": [2, 1, 2, 1], "OLD": [1, 1, 1, 1]})
        frames[cycle, bmx] = pd.DataFrame({"SEQN": [1, 2, 4], "BMXBMI": [18., 22. if suffix == "I" else 24., None]})
        mappings.append({"cycle": cycle, "tables": {
            logical: {"table": physical, "columns": {c: c for c in frames[cycle, physical]},
                      "compatibility": "Matching definitions and units in these fixture releases."}
            for logical, physical in [("demographics", demo), ("body_measures", bmx)]}})
    monkeypatch.setattr(provider, "run_session", exporter(frames, exports))
    for mapping in mappings:
        registry.invoke("nhanes-codebooks", {"study_id": study, "cycle": mapping["cycle"],
                        "tables": [entry["table"] for entry in mapping["tables"].values()]}, context=ctx)
    def field(table, col):
        return {"source": source, "table": table, "column": col}
    age = field("demographics", "RIDAGEYR")
    plan = {"study_id": study, "goal": "Ages 40 and up with BMI", "cycle_mappings": mappings,
            "required_fields": [field("demographics", "SEQN")],
            "concepts": [{"concept_id": "measurements", "label": "Measurements", "fields": [
                age, field("demographics", "RIAGENDR"), field("body_measures", "BMXBMI"), field("demographics", "OLD")]}],
            "filters": [{"description": "At least 40", "value_constraints": [{**age, "operator": ">=", "value": 40}]}],
            "operations": [{"name": "join", "source": source, "left_table": "demographics",
                            "right_table": "body_measures", "join_type": "left",
                            "description": "Retain every eligible demographics participant.",
                            "key_pairs": [{"left_column": "SEQN", "right_column": "SEQN"}]}]}
    return ctx, registry, plan, exports, frames


@pytest.mark.parametrize("changes, fields", [
    ({"name": "left_join_body_measures"}, ["name"]),
    ({"name": "left_join_BMX", "left_table": None}, ["name", "left_table"]),
    ({"source": None}, ["source"]),
    ({"source": "blackswan-2015-2016"}, ["source"]),
    ({"left_table": "DEMO_I", "right_table": "BMX_I",
      "field_refs": [{"source": "blackswan-multi-cycle", "table": table, "column": "SEQN"}
                     for table in ("demographics", "body_measures")]}, ["left_table", "right_table"]),
    ({"join_type": "outer"}, ["join_type"]),
    ({"key_pairs": [{"left_column": "RIDAGEYR", "right_column": "SEQN"}]}, ["key_pairs"]),
    ({"field_refs": [{"source": "blackswan-multi-cycle", "table": "demographics", "column": "OLD"}]}, ["field_refs"]),
    ({"predicate": "BMXBMI IS NOT NULL"}, ["predicate"]),
    ({"relationship_artifact_id": "profile"}, ["relationship_artifact_id"]),
])
def test_native_join_save_identifies_bad_fields_before_acquisition(pooled_bmi_plan, changes, fields):
    ctx, registry, plan, exports, _ = pooled_bmi_plan
    op, = plan["operations"]
    op.update(changes)
    if changes == {"source": None}:
        del op["source"]   # The live candidate used the literal join name but omitted its source.
    with pytest.raises(ToolExecutionError) as failed:
        registry.invoke("dbrag-save_dataset_plan", {"plan": plan}, context=ctx)
    assert failed.value.code == "NHANES_PLAN_UNSUPPORTED" and failed.value.recoverable
    assert not exports and not ctx.artifact_store.list_artifacts(kind="dataset_plan")
    details = failed.value.details or {}
    issues = {item["path"]: item["repair"] for item in details.get("issues", [])}
    assert set(issues) == {"operations[0]." + field for field in fields}
    assert all(issues.values())
    assert "dbrag-save_dataset_plan" in details["instruction"]
    if "source" in fields:
        assert "blackswan-multi-cycle" in issues["operations[0].source"]
    if "left_table" in fields:
        assert "demographics" in issues["operations[0].left_table"]
    if "right_table" in fields:
        assert "body_measures" in issues["operations[0].right_table"]


def test_native_join_example_produces_reviewed_projection(pooled_bmi_plan):
    ctx, registry, plan, exports, frames = pooled_bmi_plan
    op, = plan["operations"]
    op["name"] = "left_join_body_measures"
    del op["source"]
    with pytest.raises(ToolExecutionError) as failed:
        registry.invoke("dbrag-save_dataset_plan", {"plan": plan}, context=ctx)
    plan["operations"] = [(failed.value.details or {})["example_operation"]]
    draft = registry.invoke("dbrag-save_dataset_plan", {"plan": plan}, context=ctx).artifacts[0]
    registry.invoke("dbrag-validate_dataset_plan", {"plan_id": draft.id, "plan_version": draft.version}, context=ctx)
    selected = ["::".join(f[k] for k in ("source", "table", "column"))
                for f in plan["concepts"][0]["fields"] if f["column"] != "OLD"]
    _, decision = review(ctx, registry, "dbrag-request_dataset_plan_review",
                         {"plan_id": draft.id, "version": draft.version},
                         {"action": "approve", "selected_column_keys": selected})
    approved = ctx.artifact_store.require(decision["refs"][0])
    assert not exports
    ref = registry.invoke("nhanes-extract", {"plan_id": approved.id, "plan_version": approved.version}, context=ctx).artifacts[0]
    actual = pd.read_parquet(ctx.artifact_store.require(ref).content["path"])
    expected = []
    for cycle, suffix in [("2015-2016", "I"), ("2017-2018", "J")]:
        demo = frames[cycle, "DEMO_" + suffix]
        eligible = demo.loc[demo.RIDAGEYR.ge(40), ["SEQN", "RIDAGEYR", "RIAGENDR"]]
        rows = eligible.merge(frames[cycle, "BMX_" + suffix], how="left", on="SEQN")
        rows.insert(0, "CYCLE", cycle)
        expected.append(rows)
    pd.testing.assert_frame_equal(actual, pd.concat(expected, ignore_index=True), check_dtype=False)
    assert all("OLD" not in columns for _, _, columns in exports)


def test_published_join_contract_matches_native_save(pooled_bmi_plan):
    from epi_agent.artifacts import PlanOperation
    from epi_agent.nhanes_mcp.guidance import NHANES_GUIDANCE

    ctx, registry, plan, _, _ = pooled_bmi_plan
    example_line, = [line for line in NHANES_GUIDANCE.splitlines() if line.startswith('{"name": "join"')]
    plan["operations"] = [json.loads(example_line)]
    registry.invoke("dbrag-save_dataset_plan", {"plan": plan}, context=ctx)
    schema = PlanOperation.model_json_schema()["properties"]
    for key in ("name", "source", "join_type", "left_table", "right_table", "key_pairs"):
        assert schema[key].get("description"), key
    # Other studies keep their own names, annotations, and operation extensions.
    generic = {"name": "select_base", "description": "Select a count", "strategy": "local"}
    assert PlanOperation.model_validate(generic).model_dump(exclude_unset=True) == generic


@pytest.mark.parametrize("location", ["key_pairs", "field_refs"])
@pytest.mark.parametrize("operation_source", [None, "local-sql", "blackswan-2015-2016", "blackswan-multi-cycle"])
def test_nested_join_conditions_cannot_disappear(pooled_bmi_plan, location, operation_source):
    ctx, registry, plan, exports, _ = pooled_bmi_plan
    op, = plan["operations"]
    if operation_source is None:
        del op["source"]
    else:
        op["source"] = operation_source
    op["field_refs"] = [{"source": "blackswan-multi-cycle", "table": "body_measures", "column": "SEQN"}]
    op[location][0]["predicate"] = "body_measures.BMXBMI >= 30"
    with pytest.raises(ToolExecutionError) as failure:
        registry.invoke("dbrag-save_dataset_plan", {"plan": plan}, context=ctx)
    details = failure.value.details or {}
    assert f"operations[0].{location}[0].predicate" in {i.get("path") for i in details.get("issues", [])}
    assert "example_operation" not in details
    assert not exports and not ctx.artifact_store.list_artifacts(kind="dataset_plan")


@pytest.mark.parametrize("name,how", [("left_join_BMX", "inner"), ("anti_join_BMX", "left"),
                                      ("left_join_if_nonmissing", "left"), ("arbitrary_name", "inner")])
def test_conflicting_or_unknown_join_retention_has_no_executable_repair(pooled_bmi_plan, name, how):
    ctx, registry, plan, exports, _ = pooled_bmi_plan
    plan["operations"][0].update(name=name, join_type=how)
    with pytest.raises(ToolExecutionError) as failure:
        registry.invoke("dbrag-save_dataset_plan", {"plan": plan}, context=ctx)
    issue, = failure.value.details["issues"]
    assert issue["path"] == "operations[0].name"
    assert "clarif" in issue["repair"].lower()
    assert "example_operation" not in failure.value.details
    assert not exports


def test_direct_join_model_cannot_hide_conditions_from_enclosing_plan(pooled_bmi_plan):
    from epi_agent.artifacts import DatasetPlan, PlanOperation
    _, _, plan, _, _ = pooled_bmi_plan
    op, = plan["operations"]
    op["key_pairs"][0]["predicate"] = "BMXBMI > 30"
    with pytest.raises(ToolExecutionError):
        PlanOperation.model_validate(op)
    del op["source"]
    plan["operations"] = [PlanOperation.model_validate(op)]
    with pytest.raises(ToolExecutionError) as failed:
        DatasetPlan.model_validate(plan)
    assert failed.value.details["issues"][0]["path"] == "operations[0].key_pairs[0].predicate"


@pytest.mark.parametrize("left,right", [
    ("DEMO_I", "BMX_I"), ("BMX_I", "DEMO_I"), ("body_measures", "demographics"),
    (None, "body_measures"), ("demographics", None), (None, None),
])
def test_invalid_join_endpoints_never_generate_an_executable_population(pooled_bmi_plan, left, right):
    from epi_agent.artifacts import DatasetPlan
    from epi_agent.nhanes_mcp.cycles import selected_mappings

    ctx, registry, raw, exports, _ = pooled_bmi_plan
    op, = raw["operations"]
    for field, value in [("left_table", left), ("right_table", right)]:
        if value is None:
            del op[field]
        else:
            op[field] = value
    source = provider.source_for(ctx.studies.get(raw["study_id"]))
    with pytest.raises(ToolExecutionError) as bound:
        selected_mappings(DatasetPlan.model_validate(raw), source)
    with pytest.raises(ToolExecutionError) as saved:
        registry.invoke("dbrag-save_dataset_plan", {"plan": raw}, context=ctx)
    assert bound.value.details == saved.value.details
    details = saved.value.details
    assert "example_operation" not in details
    issues = {issue["path"]: issue["repair"] for issue in details["issues"]}
    if left != "demographics":
        assert "demographics" in issues["operations[0].left_table"]
    if right != "body_measures":
        assert "body_measures" in issues["operations[0].right_table"]
    assert "population" in details["instruction"] and "clarif" in details["instruction"]
    assert not exports and not ctx.artifact_store.list_artifacts(kind="dataset_plan")


def test_multi_join_repair_preserves_submitted_left_table_and_order(pooled_bmi_plan):
    ctx, registry, raw, exports, frames = pooled_bmi_plan
    first, = raw["operations"]
    second = {**first, "left_table": "body_measures", "right_table": "labs", "name": "left_join_labs"}
    del second["source"]
    raw["concepts"][0]["fields"].append({"source": first["source"], "table": "labs", "column": "LAB"})
    for mapping in raw["cycle_mappings"]:
        cycle = mapping["cycle"]
        table = "LAB_" + mapping["tables"]["demographics"]["table"][-1]
        frames[cycle, table] = pd.DataFrame({"SEQN": [2], "LAB": [1.]})
        mapping["tables"]["labs"] = {"table": table, "columns": {"SEQN": "SEQN", "LAB": "LAB"},
                                    "compatibility": "Same measurement in both releases."}
        registry.invoke("nhanes-codebooks", {"study_id": raw["study_id"], "cycle": cycle, "tables": [table]}, context=ctx)
    raw["operations"] = [second, first]
    with pytest.raises(ToolExecutionError) as wrong_order:
        registry.invoke("dbrag-save_dataset_plan", {"plan": raw}, context=ctx)
    details = wrong_order.value.details
    assert "example_operation" not in details
    assert "operations[0].left_table" in {issue["path"] for issue in details["issues"]}
    raw["operations"] = [first, second]
    with pytest.raises(ToolExecutionError) as eligible:
        registry.invoke("dbrag-save_dataset_plan", {"plan": raw}, context=ctx)
    example = eligible.value.details["example_operation"]
    assert (example["left_table"], example["right_table"], example["join_type"]) == ("body_measures", "labs", "left")
    raw["operations"][1] = example
    draft = registry.invoke("dbrag-save_dataset_plan", {"plan": raw}, context=ctx).artifacts[0]
    registry.invoke("dbrag-validate_dataset_plan", {"plan_id": draft.id, "plan_version": draft.version}, context=ctx)
    assert not exports
