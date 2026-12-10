from __future__ import annotations

import pytest

from api.schemas import DatasetPlanReviewView
from db_rag.catalog import SchemaCatalog
from epi_agent.artifacts import DatasetPlan, StateArtifactStore
from epi_agent.db_rag.reviews import _nhanes_review_details, _plan_review_view
from epi_agent.nhanes_mcp import provider
from epi_agent.protocol import ToolContext, ToolExecutionError
from epi_agent.studies import StudyBundle, StudyRegistry

CYCLES = ["2017-2018", "2021-2023"]
STUDY = "nhanes-multi-cycle"
SOURCE = "blackswan-multi-cycle"
WARNING = (
    "2021-2023 used a redesigned sample and methods. NCHS cautions against pooling it "
    "with earlier releases and recommends separate estimates."
)


@pytest.fixture
def pooled_plan(tmp_path, monkeypatch):
    studies = provider.bind_studies(StudyRegistry(), {
        "EPI_NHANES_MCP_ONLY": "1",
        "EPI_NHANES_MCP_CYCLES": ",".join(CYCLES),
        "NHANES_MCP_CACHE": str(tmp_path / "cache"),
    })
    store = StateArtifactStore()
    context = ToolContext(studies=studies, artifact_store=store, thread_id="review-thread", policy=None)
    pins = {}
    mappings = []
    for cycle, suffix in zip(CYCLES, ("J", "L"), strict=True):
        demo = f"DEMO_{suffix}"
        questionnaire = f"DIQ_{suffix}"
        design_fields = {
            f"STR_{suffix}": {
                "label": {"J": "Masked stratum", "L": "Masked variance pseudo-stratum"}[suffix],
                "question": "Should not replace the stratum label.",
            },
            f"PSU_{suffix}": {"label": "Masked primary sampling unit"},
            f"AGE_{suffix}": {"label": " ", "question": "How old are you in years?"},
            f"WT_{suffix}": {"label": "Interview weight"} if suffix == "J" else {},
            f"EXTRA_{suffix}": {"question": "A long questionnaire prompt. " * 20},
        }
        for table, fields in [
            (demo, {"SEQN": {"label": "Respondent sequence number"}, **design_fields}),
            (questionnaire, {"SEQN": {}, "DIQ010": {"label": "Doctor diagnosed diabetes"}}),
        ]:
            book = {"cycle": cycle, "table": table, "fields": fields}
            pinned = store.save_artifact(
                kind="nhanes_codebook", content=book,
                provenance={"study_id": STUDY, "thread_id": context.thread_id},
            )
            pins[f"{cycle}/{table}"] = pinned.id
            # A later inspection of the same release/file must not replace the reviewed record.
            if table == demo:
                store.save_artifact(
                    kind="nhanes_codebook",
                    content={**book, "fields": {name: {"label": "Later inspection"} for name in fields}},
                    provenance={"study_id": STUDY, "thread_id": context.thread_id},
                )
        mappings.append({
            "cycle": cycle,
            "tables": {
                "demographics": {
                    "table": demo,
                    "columns": {"SEQN": "SEQN", "stratum": f"STR_{suffix}", "cluster": f"PSU_{suffix}",
                                "age": f"AGE_{suffix}", "weight": f"WT_{suffix}", "extra": f"EXTRA_{suffix}"},
                    "compatibility": "The participant key and survey fields align.",
                },
                "diabetes": {
                    "table": questionnaire, "columns": {"SEQN": "SEQN", "diagnosis": "DIQ010"},
                    "compatibility": "Original diagnosis codes align.",
                },
            },
        })

    def field(column, table="demographics"):
        return {"source": SOURCE, "table": table, "column": column}

    plan = DatasetPlan(
        study_id=STUDY,
        goal="Compare adult diagnosed-diabetes prevalence, confidence intervals and the percentage-point difference.",
        required_fields=[field("SEQN")],
        concepts=[
            {"concept_id": "design", "label": "Masked variance design variables",
             "fields": [field("stratum"), field("cluster")]},
            {"concept_id": "eligibility", "label": "Eligibility and weighting",
             "fields": [field("age"), field("weight"), field("extra"), field("diagnosis", "diabetes")]},
        ],
        filters=[{"description": "Adults age 20 or older",
                  "value_constraints": [{**field("age"), "operator": ">=", "value": 20}]}],
        operations=[{"name": "join", "source": SOURCE, "left_table": "demographics", "right_table": "diabetes",
                     "join_type": "left", "key_pairs": [{"left_column": "SEQN", "right_column": "SEQN"}]}],
        cycle_mappings=mappings,
        pool_derivations=[{"kind": "cycle_stratum", "input_column": "stratum", "output_column": "pooled_stratum"}],
        source_codebooks=pins,
    )

    def forbidden(*args, **kwargs):
        pytest.fail("The review tried to fetch fresh NHANES metadata")

    monkeypatch.setattr(provider, "run_session", forbidden)
    return plan, context


def review(plan, context):
    return _plan_review_view(plan, context=context, plan_id="draft", version=1)


def test_short_goal_preserves_complete_technical_details_and_plan(pooled_plan):
    plan, context = pooled_plan
    original_plan = plan.model_dump(mode="json")
    original_artifacts = context.artifact_store.snapshot()
    view = review(plan, context)

    assert view["goal"] == plan.goal
    assert view["cycles"] == [mapping.cycle for mapping in plan.cycle_mappings]
    assert view["warnings"] == [WARNING]
    details = view["technical_details"]
    assert "Output grain is CYCLE" in details
    assert 'Include participants meeting "demographics"."age" >= 20.' in details
    assert "Keep all rows from demographics when linking diabetes by SEQN." in details
    assert "Retain stratum and form pooled_stratum from CYCLE and the original stratum." in details
    assert "2021-2023 demographics uses DEMO_L (SEQN = SEQN, stratum = STR_L" in details
    assert details == _nhanes_review_details(plan, context)
    assert view["filters"] == plan.filters
    assert view["joins"][0]["join_type"] == "left"
    assert view["joins"][0]["key_pairs"] == [{"left_column": "SEQN", "right_column": "SEQN"}]
    assert view["required_fields"][0]["key"] == f"{SOURCE}::demographics::SEQN"
    assert plan.model_dump(mode="json") == original_plan
    assert context.artifact_store.snapshot() == original_artifacts

    parsed = DatasetPlanReviewView.model_validate(view)
    assert parsed.model_dump(mode="json") == view


def test_pooled_field_descriptions_use_exact_pinned_codebooks(pooled_plan):
    plan, context = pooled_plan
    view = review(plan, context)
    groups = view["concept_groups"]
    columns = {field["column"]: field for group in groups for field in group["columns"]}

    assert groups[0]["concept_id"] == "design"
    assert groups[0]["concept_label"] == "Masked variance design variables"
    assert [field["column"] for field in groups[0]["columns"]] == ["stratum", "cluster"]
    assert columns["stratum"]["description"] != columns["cluster"]["description"]
    assert columns["stratum"]["description"] == (
        "2017-2018: Masked stratum · 2021-2023: Masked variance pseudo-stratum"
    )
    assert columns["cluster"]["description"] == "Masked primary sampling unit"
    assert columns["age"]["description"] == "How old are you in years?"
    assert columns["weight"]["description"] == "2017-2018: Interview weight"
    assert columns["extra"].get("description", "") == ""
    assert columns["diagnosis"]["description"] == "Doctor diagnosed diabetes"
    assert columns["stratum"]["key"] == f"{SOURCE}::demographics::stratum"
    assert columns["stratum"]["roles"] == ["requested"]
    assert set(view["selected_fields"]) == {column["key"] for column in columns.values()}


def test_missing_nhanes_pin_keeps_the_existing_recoverable_error(pooled_plan):
    plan, context = pooled_plan
    plan.source_codebooks["2021-2023/DEMO_L"] = "unavailable"

    with pytest.raises(ToolExecutionError, match="Inspect exact CDC codebooks") as rejected:
        review(plan, context)
    assert rejected.value.recoverable


def test_sql_descriptions_come_from_the_selected_study_and_exact_source():
    def study(study_id, description):
        catalog = SchemaCatalog({"columns": [
            {"source": "other", "table": "participants", "column": "age", "description": "Wrong source"},
            {"source": "source", "table": "participants", "column": "age", "description": description},
            {"source": "other", "table": "participants", "column": "height", "description": "Wrong height"},
        ]})
        return StudyBundle(study_id, study_id, None, catalog, {"source": object(), "other": object()})

    context = ToolContext(
        studies=StudyRegistry((study("earlier", "Wrong study"), study("selected", "Age in completed years"))),
        artifact_store=StateArtifactStore(), thread_id="sql-review-thread", policy=None,
    )
    plan = DatasetPlan(study_id="selected", goal="Compare ages.", concepts=[{
        "concept_id": "demo", "label": "Demographics", "fields": [
            {"source": "source", "table": "participants", "column": "age"},
            {"source": "source", "table": "participants", "column": "height"},
        ],
    }])
    view = review(plan, context)
    age, height = view["concept_groups"][0]["columns"]

    assert age["description"] == "Age in completed years"
    assert height.get("description", "") == ""
    assert view["cycles"] == view["warnings"] == []
    assert view["technical_details"] == ""
    assert view["goal"] == plan.goal


def test_historical_review_view_preserves_its_text_and_defaults_display_fields():
    legacy = {
        "dataset_title": "Historical plan",
        "goal": "Saved goal.\nSaved technical information.",
        "concept_groups": [],
        "selected_fields": [],
        "filters": [],
        "joins": [],
        "unresolved_scientific_choices": [],
    }

    view = DatasetPlanReviewView.model_validate(legacy)
    assert view.goal == legacy["goal"]
    assert view.cycles == view.warnings == []
    assert view.technical_details == ""
