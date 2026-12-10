#!/usr/bin/env python3.12
"""Verify the readable two-release NHANES plan review through the real browser and API."""
from __future__ import annotations

from pathlib import Path
import sys

if __name__ == "__main__":
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from epi_agent.artifacts import dataset_plan_from_artifact
from epi_agent.nhanes_mcp.transform import filters_sql
from epi_agent.protocol import ArtifactRef
from scripts.review_continuation_smoke import main
from scripts.smoke_nhanes_mcp_extraction_real import MODEL, checkpoint_store, record
from scripts.smoke_nhanes_mcp_only_real import PROMPT_LABEL, assert_no_participant_data, identity
from scripts.smoke_nhanes_python_extraction_real import prepare_environment

STUDY = "nhanes-multi-cycle"
SOURCE = "blackswan-multi-cycle"
RELEASES = {"2017-2018": "DEMO_J", "2021-2023": "DEMO_L"}
FIELDS = {"RIDAGEYR", "WTINT2YR", "SDMVSTRA", "SDMVPSU"}
QUESTION = (
    "Prepare a participant dataset to compare the age distribution of adults across NHANES 2017-2018 "
    "and August 2021-August 2023. Use nhanes-multi-cycle and inspect DEMO_J for 2017-2018 and DEMO_L "
    "for 2021-2023. Include one row per (CYCLE, SEQN) for adults with RIDAGEYR >= 20. "
    "Return the original age (RIDAGEYR), interview weight (WTINT2YR), masked stratum (SDMVSTRA), "
    "and masked primary sampling unit (SDMVPSU). Put SDMVSTRA and SDMVPSU together under the concept "
    "'Masked variance design variables'. Keep the original interview weights for separate release estimates. "
    "Use a brief one-sentence scientific goal in the plan. Stop at the dataset plan review for my approval "
    "before obtaining any participant files, extracting the dataset, or running an analysis."
)


def verify_review(view, plan, store, thread):
    """Compare the displayed review with its draft and pinned physical codebooks."""
    assert plan.study_id == STUDY
    assert plan.goal.strip() and view["goal"] == plan.goal, view["goal"]
    assert set(view["cycles"]) == set(RELEASES)
    assert view["cycles"] == [mapping.cycle for mapping in plan.cycle_mappings]
    assert any("2021-2023" in warning and "cautions" in warning for warning in view["warnings"])
    assert set(plan.source_codebooks) == {f"{cycle}/{table}" for cycle, table in RELEASES.items()}
    assert view["filters"] and plan.filters

    details = view["technical_details"]
    assert "Output grain is CYCLE and the selected participant ID." in details
    assert details.strip() not in view["goal"]
    logical_columns = {}
    codebook_labels = {}
    first_logical_book = None
    for mapping in plan.cycle_mappings:
        cycle = mapping.cycle
        (logical, physical), = mapping.tables.items()
        assert physical.table == RELEASES[cycle]
        assert f"{cycle} {logical} uses {physical.table} (" in details
        assert physical.compatibility in details
        pinned = store.require(plan.source_codebooks[f"{cycle}/{physical.table}"])
        assert pinned.kind == "nhanes_codebook" and pinned.status == "active"
        assert pinned.provenance["study_id"] == STUDY and pinned.provenance["thread_id"] == thread
        assert (pinned.content["cycle"], pinned.content["table"]) == (cycle, physical.table)
        assert set(physical.columns.values()) == FIELDS | {"SEQN"}
        for column, name in physical.columns.items():
            assert f"{column} = {name}" in details
            coordinate = (logical, column)
            assert logical_columns.setdefault(name, coordinate) == coordinate
            if name in {"SDMVSTRA", "SDMVPSU"}:
                label = pinned.content["fields"][name]["label"].strip()
                assert label, (cycle, name)
                codebook_labels.setdefault(name, {})[cycle] = label
        if first_logical_book is None:
            first_logical_book = {logical: {
                **pinned.content,
                "fields": {column: pinned.content["fields"][name] for column, name in physical.columns.items()},
            }}

    predicate, _ = filters_sql(plan.filters, SOURCE, first_logical_book)
    assert f"Include participants meeting {predicate}." in details
    assert "20" in predicate and logical_columns["RIDAGEYR"][1] in predicate

    groups = view["concept_groups"]
    columns = {column["key"]: column for group in groups for column in group["columns"]}
    field_keys = {name: "::".join((SOURCE, *logical_columns[name])) for name in FIELDS}
    expected_keys = set(field_keys.values())
    assert set(columns) == expected_keys and set(view["selected_fields"]) == expected_keys
    stratum_key = field_keys["SDMVSTRA"]
    cluster_key = field_keys["SDMVPSU"]
    design = next(group for group in groups if columns[stratum_key] in group["columns"])
    assert columns[cluster_key] in design["columns"], "Survey stratum and PSU should share a concept"
    for name, key in (("SDMVSTRA", stratum_key), ("SDMVPSU", cluster_key)):
        labels = codebook_labels[name]
        description = columns[key]["description"]
        if len(set(labels.values())) == 1:
            assert description == next(iter(labels.values())), (name, description, labels)
        else:
            for cycle, label in labels.items():
                assert f"{cycle}: {label}" in description, (name, description, labels)
    assert columns[stratum_key]["description"] != columns[cluster_key]["description"]
    return columns, stratum_key, cluster_key, codebook_labels


def exercise(page, conversation, out, stage):
    from playwright.sync_api import expect

    def timeout():
        return min(8000, conversation.remaining_ms())

    options = conversation.get("/api/runtime/options").json()
    record(out / "runtime-options.json", options)
    assert any(model["id"] == MODEL and model["provider"] == "bedrock" for model in options["models"])
    page.get_by_label("Model", exact=True).select_option(MODEL, timeout=timeout())
    page.get_by_label(PROMPT_LABEL).fill(QUESTION, timeout=timeout())
    page.get_by_role("button", name="Send", exact=True).click(timeout=timeout())
    conversation.wait_for_thread()
    state = conversation.wait_review("dataset_plan_review", "initial-plan")
    assert state["model_name"] == MODEL
    event = state["active_interrupt"]
    view = event["view"]
    reference = ArtifactRef(**identity(event["artifact"]))
    store = checkpoint_store(conversation.checkpoint, conversation.thread, out / "initial-checkpoint.json")
    draft = store.require(reference)
    assert draft.status == event["artifact"]["expected_status"] == "draft"
    assert_no_participant_data(out, state, store, "initial")

    columns, stratum, cluster, labels = verify_review(view, dataset_plan_from_artifact(draft), store, conversation.thread)
    record(out / "pinned-design-labels.json", labels)
    stage("checkpoint_review_verified", plan=identity(event["artifact"]), cycles=view["cycles"])

    panel = page.get_by_role("region", name="Review dataset plan", exact=True)

    def button(name):
        return panel.get_by_role("button", name=name, exact=True)

    def checkbox(key):
        column = columns[key]
        name = f"{column['table']} · {column['column']}"
        return panel.get_by_role("checkbox", name=name, exact=True)

    def selected_keys():
        expect(panel.get_by_role("checkbox")).to_have_count(len(columns), timeout=timeout())
        return sorted(key for key in columns if checkbox(key).is_checked(timeout=timeout()))

    def assert_warnings_and_filters():
        for warning in view["warnings"]:
            expect(panel.get_by_role("list", name="Scientific warnings").get_by_text(warning, exact=True)).to_be_visible(timeout=timeout())
        filters = panel.locator(".db-rag-filter-summary")
        expect(filters.get_by_role("listitem")).to_have_count(len(view["filters"]), timeout=timeout())
        for item in view["filters"]:
            display = item.get("description") or item.get("predicate")
            if display:
                expect(filters.get_by_text(display, exact=True)).to_be_visible(timeout=timeout())

    expect(panel.get_by_text(view["goal"], exact=True)).to_be_visible(timeout=timeout())
    expect(panel.locator(".db-rag-review-cycles")).to_have_text(
        "Selected releases · " + " · ".join(view["cycles"]), timeout=timeout(),
    )
    details = panel.locator("details.db-rag-technical-details")
    summary = details.locator("summary")
    text = details.locator("p")
    expect(summary).to_have_text("Technical details", timeout=timeout())
    assert details.get_attribute("open", timeout=timeout()) is None
    expect(text).to_be_hidden(timeout=timeout())
    assert_warnings_and_filters()
    button("All concepts").click(timeout=timeout())
    for key in (stratum, cluster):
        description = checkbox(key).locator("xpath=..").get_by_text(columns[key]["description"], exact=True)
        expect(description).to_be_visible(timeout=timeout())
    initial = selected_keys()
    assert initial == sorted(view["selected_fields"])
    checkbox(stratum).uncheck(timeout=timeout())
    before = selected_keys()
    assert before == sorted(set(initial) - {stratum})
    page.screenshot(path=str(out / "closed-review.png"), timeout=timeout())

    summary.press("Enter", timeout=timeout())
    expect(text).to_be_visible(timeout=timeout())
    assert text.text_content(timeout=timeout()) == view["technical_details"]
    assert_warnings_and_filters()
    after_disclosure = selected_keys()
    assert after_disclosure == before
    button("Step by step").click(timeout=timeout())
    expect(button("Step by step")).to_have_attribute("aria-pressed", "true", timeout=timeout())
    button("All concepts").click(timeout=timeout())
    after_modes = selected_keys()
    assert after_modes == before
    record(out / "review-selection.json", {
        "initial": initial, "before_disclosure": before, "after_disclosure": after_disclosure,
        "after_mode_switch": after_modes,
    })
    stage("browser_review_verified", stratum_key=stratum, cluster_key=cluster, selected_fields=after_modes)

    final = conversation.state()
    record(out / "final-plan.json", final)
    assert final["active_interrupt"] == event
    final_store = checkpoint_store(conversation.checkpoint, conversation.thread, out / "final-checkpoint.json")
    assert final_store.require(reference) == draft
    assert not any(item.status == "approved" for item in final_store.list_artifacts(kind="dataset_plan"))
    assert not final_store.list_artifacts(kind="extraction_code")
    assert_no_participant_data(out, final, final_store, "final")
    stage("stopped_at_plan_review")


if __name__ == "__main__":
    main(
        "dataset_plan_review_clarity", exercise_callback=exercise, initial_request=QUESTION,
        prepare_environment=prepare_environment, require_empty=True,
    )
