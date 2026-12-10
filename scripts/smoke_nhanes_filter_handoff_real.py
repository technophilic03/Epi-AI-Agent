#!/usr/bin/env python3.12
"""Review, extract, and download NHANES data with age as an eligibility-only input."""
from __future__ import annotations

import hashlib
from itertools import product
import sys
from pathlib import Path
from urllib.parse import urlsplit

if __name__ == "__main__":
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from scripts.review_continuation_smoke import main, review_goal_text
from scripts.smoke_nhanes_mcp_extraction_real import MODEL, checkpoint_store, record
from scripts.smoke_nhanes_mcp_only_real import (
    CYCLE, PROMPT_LABEL, SOURCE, STUDY, artifact_identity, assert_no_participant_data, identity,
)

TABLE = "DEMO_J"
OUTPUTS = ["SEQN", "RIAGENDR"]
PHYSICAL_INPUTS = {*OUTPUTS, "RIDAGEYR"}
QUESTION = (
    "Using NHANES 2017-2018, extract one row per participant aged 20 or older. "
    "Return only participant ID (SEQN) and the original sex code (RIAGENDR). "
    "Use age only for eligibility and keep it out of the dataset. "
    "Show the dataset plan for my approval. Do not run an analysis."
)


def expected_cohort(demographics):
    return demographics.loc[demographics.RIDAGEYR.ge(20), OUTPUTS]


def verify_cohort(observed, expected, aliases):
    import pandas as pd

    assert observed.columns.is_unique and set(observed.columns) == set(aliases), list(observed.columns)
    assert sorted(aliases.values()) == sorted(OUTPUTS), aliases
    actual = observed.rename(columns=aliases).set_index("SEQN").sort_index()[["RIAGENDR"]]
    reference = expected.set_index("SEQN").sort_index()[["RIAGENDR"]]
    assert actual.index.is_unique and not actual.index.hasnans, "Expected exactly one row per participant ID"
    assert actual.index.tolist() == reference.index.tolist(), "Participant IDs differ from independent age-20+ eligibility"
    pd.testing.assert_frame_equal(actual, reference, check_dtype=False, check_index_type=False, check_exact=True)


def stored_review_artifact(store, review):
    from epi_agent.protocol import ArtifactRef

    reference = review["artifact"]
    stored = store.require(ArtifactRef(**identity(reference)))
    assert stored.status == reference["expected_status"], reference
    return stored


def filter_source_references(plan):
    return [
        {"reference_type": key, "source_form": "explicit" if "source" in reference else "omitted",
         "reference": reference}
        for entry in plan.filters
        for key in ("value_constraints", "referenced_columns")
        for reference in entry.get(key, [])
    ]


def verify_plan(store, stored, *, exact_projection):
    """Probe the saved predicate and raw sex code across all published age years."""
    import duckdb
    import pandas as pd
    from epi_agent.artifacts import dataset_plan_from_artifact
    from epi_agent.db_rag.tools import _plan_output_fields
    from epi_agent.nhanes_mcp.transform import compile_plan

    plan = dataset_plan_from_artifact(stored)
    assert plan.study_id == STUDY and set(plan.source_codebooks) == {TABLE} and not plan.operations and not plan.reductions
    identifier, = plan.required_fields
    sex, = [field for field in _plan_output_fields(plan)
            if (field.source, field.table, field.column) == (SOURCE, TABLE, "RIAGENDR")]
    assert (identifier.source, identifier.table, identifier.column) == (SOURCE, TABLE, "SEQN")
    aliases = {field.output_column or field.column: field.column for field in (identifier, sex)}
    book = store.require(plan.source_codebooks[TABLE])
    assert book.kind == "nhanes_codebook" and book.status == "active"
    assert (book.provenance.get("study_id"), book.provenance.get("source_id")) == (STUDY, SOURCE)
    assert (book.content["cycle"], book.content["table"]) == (CYCLE, TABLE)
    sql, needed, _ = compile_plan(plan, SOURCE, {TABLE: book.content})
    assert set(needed) == {TABLE} and PHYSICAL_INPUTS <= needed[TABLE], needed
    if exact_projection:
        assert needed[TABLE] == PHYSICAL_INPUTS, needed
        assert sum(len(concept.fields) for concept in plan.concepts) == 1
    probe = pd.DataFrame(product([*range(81), None], [1, 2]), columns=["RIDAGEYR", "RIAGENDR"])
    probe["SEQN"] = range(1, len(probe) + 1)
    for extra in sorted(needed[TABLE] - PHYSICAL_INPUTS):
        probe[extra] = None
    with duckdb.connect(config={"threads": 1}) as con:
        con.register(TABLE, probe)
        observed = con.execute(sql).fetchdf()
    if not exact_projection:
        observed = observed.loc[:, list(aliases)]
    verify_cohort(observed, expected_cohort(probe), aliases)
    return plan, aliases


def verify_acquisition(details, approved, book, cache):
    assert (details["plan_id"], details["plan_version"]) == (approved.id, approved.version)
    assert details["cycle"] == CYCLE and details["codebooks"] == approved.content["source_codebooks"]
    call, = details["calls"]
    assert call["tool"] == "export_source" and call["arguments"] == {"table": TABLE}, call
    source, = details["sources"]
    assert (source["cycle"], source["table"]) == (CYCLE, TABLE) and sorted(source["columns"]) == sorted(PHYSICAL_INPUTS)
    assert source["codebook_sha256"] == book.content["sha256"]
    acquisition = source["acquisition"]
    assert acquisition["kind"] == "cdc_download", acquisition
    url = urlsplit(acquisition["url"])
    host = url.hostname or ""
    assert url.scheme == "https" and (host == "cdc.gov" or host.endswith(".cdc.gov")), acquisition
    assert Path(url.path).name.casefold() == f"{TABLE}.xpt".casefold(), acquisition
    path = cache / CYCLE / f"{TABLE}.xpt"
    assert path.is_file() and not path.is_symlink(), path
    with path.open("rb") as stream:
        assert hashlib.file_digest(stream, "sha256").hexdigest() == source["xpt_sha256"]
    return path


def exercise(page, conversation, out, stage):
    import pandas as pd
    import pyreadstat
    from playwright.sync_api import expect
    from epi_agent.datasets import resolve_dataset
    from epi_agent.protocol import ToolContext, ToolExecutionError
    from epi_agent.studies import StudyRegistry
    from utils.dataset_artifacts import load_dataset_artifact
    from utils.user_storage import UserStorageLayout

    def timeout():
        return min(8000, conversation.remaining_ms())

    def snapshot(label):
        return checkpoint_store(conversation.checkpoint, conversation.thread, out / f"{label}-checkpoint.json")

    options = conversation.get("/api/runtime/options").json()
    record(out / "runtime-options.json", options)
    assert any(model["id"] == MODEL and model["provider"] == "bedrock" for model in options["models"])
    page.get_by_label("Model", exact=True).select_option(MODEL, timeout=timeout())
    page.get_by_label(PROMPT_LABEL).fill(QUESTION, timeout=timeout())
    page.get_by_role("button", name="Send", exact=True).click(timeout=timeout())
    conversation.wait_for_thread()
    initial_state = conversation.wait_review("dataset_plan_review", "initial-plan")
    assert initial_state["model_name"] == MODEL
    plan_review = initial_state["active_interrupt"]
    initial_store = snapshot("initial-plan")
    assert_no_participant_data(out, initial_state, initial_store, "initial-plan")
    draft = stored_review_artifact(initial_store, plan_review)
    initial_plan, _ = verify_plan(initial_store, draft, exact_projection=False)
    record(out / "draft-filter-references.json", filter_source_references(initial_plan))

    view = plan_review["view"]
    panel = page.get_by_role("region", name="Review dataset plan")
    goal = review_goal_text(plan_review, draft.model_dump(mode="json"))
    expect(panel.get_by_text(goal, exact=True)).to_be_visible(timeout=timeout())
    details = panel.locator("details.db-rag-technical-details")
    technical = view["technical_details"]
    assert f"CDC NHANES {CYCLE} via Black Swan MCP." in technical and f'"{TABLE}"."RIDAGEYR"' in technical
    details.locator("summary").click(timeout=timeout())
    expect(details.locator("p")).to_be_visible(timeout=timeout())
    assert details.locator("p").text_content(timeout=timeout()) == technical
    required, = view["required_fields"]
    assert (required["source"], required["table"], required["column"]) == (SOURCE, TABLE, "SEQN")
    expect(panel.get_by_text(f"{TABLE} · SEQN", exact=True)).to_be_visible(timeout=timeout())
    panel.get_by_role("button", name="All concepts", exact=True).click(timeout=timeout())
    page.screenshot(path=str(out / "initial-plan.png"), timeout=min(3000, timeout()))
    columns = [column for group in view["concept_groups"] for column in group["columns"]]
    sex_key = f"{SOURCE}::{TABLE}::RIAGENDR"
    assert [column["key"] for column in columns].count(sex_key) == 1
    interventions = []
    for column in columns:
        assert column["roles"] == ["requested"], column
        key = column["key"]
        checkbox = panel.get_by_role("checkbox", name=f"{column['table']} · {column['column']}", exact=True)
        assert checkbox.is_checked(timeout=timeout()) == (key in view["selected_fields"]), key
        selected = key == sex_key
        if selected != (key in view["selected_fields"]):
            checkbox.set_checked(selected, timeout=timeout())
            interventions.append({"key": key, "selected": selected})
    record(out / "review-selection.json", {"initial": view["selected_fields"], "interventions": interventions,
                                           "approved": [sex_key]})
    page.screenshot(path=str(out / "plan-before-approval.png"), timeout=min(3000, timeout()))
    stage("plan_review_verified", draft=identity(plan_review["artifact"]), checkbox_interventions=interventions)
    panel.get_by_role("button", name="Approve plan and extract", exact=True).click(timeout=timeout())

    pending_state = conversation.wait_review("dataset_review", "dataset-review", after=plan_review["id"])
    pending = snapshot("pending-dataset")
    dataset = stored_review_artifact(pending, pending_state["active_interrupt"])
    assert dataset.kind == "subset" and dataset.status == "pending_review"
    assert pending.snapshot().get("active_dataset_id") is None
    restored_draft = pending.require(draft.id)
    assert restored_draft.content == draft.content
    approved, = [item for item in pending.list_artifacts(kind="dataset_plan") if item.status == "approved"]
    assert approved.provenance["supersedes"] == draft.id and approved.version == draft.version + 1
    approved_plan, aliases = verify_plan(pending, approved, exact_projection=True)
    assert approved_plan.filters == initial_plan.filters and approved_plan.source_codebooks == initial_plan.source_codebooks
    references = filter_source_references(approved_plan)
    record(out / "approved-filter-references.json", references)
    record(out / "approved-plan.json", approved)

    provenance = dataset.content["provenance"]
    record(out / "dataset-provenance.json", provenance)
    assert provenance["source"] == "nhanes_mcp"
    details = provenance["nhanes_mcp"]
    book = pending.require(approved_plan.source_codebooks[TABLE])
    xpt = verify_acquisition(details, approved, book, out / "cache")
    cdc = pyreadstat.read_xport(xpt)[0]
    assert len(cdc) == details["sources"][0]["raw_rows"]
    expected = expected_cohort(cdc)
    assert len(expected), "Empty reference cohort from CDC"
    storage = UserStorageLayout(out / "runtime").thread(conversation.owner, conversation.thread)
    observed, schema = load_dataset_artifact(dataset.content, runtime_root=storage)
    assert set(schema) == set(aliases) and dataset.content["columns"] == list(observed.columns)
    lineage = provenance["output_column_sources"]
    assert set(lineage) == set(aliases)
    for alias, column in aliases.items():
        source, = lineage[alias]["source_fields"]
        assert (source["source"], source["table"], source["column"]) == (SOURCE, TABLE, column)
    verify_cohort(observed, expected, aliases)

    dataset_ref = artifact_identity(dataset)
    dataset_args = {f"dataset_{key}": value for key, value in dataset_ref.items()}

    def resolve(store):
        context = ToolContext(studies=StudyRegistry(), artifact_store=store, thread_id=conversation.thread, policy=None)
        return resolve_dataset(dataset_args, context, runtime_root=storage)

    try:
        resolve(pending)
    except ToolExecutionError as error:
        assert error.code == "DATASET_NOT_SELECTABLE"
    else:
        raise AssertionError("Python resolved an unapproved dataset")
    download_path = conversation.thread_path(f"/datasets/{dataset.id}/download")
    pending_download = conversation.session.get(conversation.url + download_path, timeout=3)
    record(out / "pending-download.json", {"status_code": pending_download.status_code})
    assert pending_download.status_code == 404, "Pending dataset is downloadable"
    approve_button = page.get_by_role("button", name="Approve", exact=True)
    expect(approve_button).to_be_visible(timeout=timeout())
    page.screenshot(path=str(out / "dataset-review.png"), timeout=min(3000, timeout()))
    stage("pending_dataset_verified", plan=artifact_identity(approved), filter_source_references=references,
          dataset=dataset_ref, participant_count=len(expected), columns=list(observed.columns))
    approve_button.click(timeout=timeout())

    conversation.wait_done()
    published = snapshot("approved-dataset")
    active, parquet = resolve(published)
    assert active.status == "active" and artifact_identity(active) == dataset_ref
    assert published.require(approved.id).model_dump(mode="json") == approved.model_dump(mode="json")
    pd.testing.assert_frame_equal(parquet, observed, check_exact=True)
    final_state = conversation.state()
    record(out / "approved-dataset.json", final_state)
    attachments = [(message, attachment) for message in final_state["conversation"] for attachment in message["attachments"]
                   if attachment["id"] == active.id and attachment["relationship"] == "output"]
    assert attachments, "The approved dataset was not published to the conversation"
    message, attachment = attachments[-1]
    filename = attachment["filename"] or attachment["label"] or attachment["id"]
    message_box = page.locator(f"#message-{message['id']}")
    download_button = message_box.get_by_role("button", name=f"Download {filename}", exact=True)
    expect(download_button).to_be_enabled(timeout=timeout())
    with page.expect_download(timeout=timeout()) as download_info:
        download_button.click(timeout=timeout())
    csv_path = out / "dataset.csv"
    download_info.value.save_as(csv_path)
    downloaded = pd.read_csv(csv_path, float_precision="round_trip")
    pd.testing.assert_frame_equal(downloaded, observed, check_dtype=False, check_exact=True)
    verify_cohort(downloaded, expected, aliases)
    stage("approved_csv_and_cdc_comparison_verified", csv_sha256=hashlib.sha256(csv_path.read_bytes()).hexdigest())


if __name__ == "__main__":
    main("nhanes_filter_handoff", exercise_callback=exercise, initial_request=QUESTION)
