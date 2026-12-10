#!/usr/bin/env python3.12
"""Verify approved pooled NHANES Python preparation and replacement through the real UI."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
import sys
from urllib.parse import urlsplit

if __name__ == "__main__":
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from scripts.review_continuation_smoke import main
from scripts.smoke_nhanes_mcp_extraction_real import MODEL, checkpoint_store, record
from scripts.smoke_nhanes_mcp_only_real import PROMPT_LABEL, artifact_identity, assert_no_participant_data, identity

RELEASES = {"2015-2016": "I", "2017-2018": "J"}
DEMOGRAPHICS = ["SEQN", "RIDAGEYR", "RIAGENDR"]
SOURCE = "blackswan-multi-cycle"
STUDY = "nhanes-multi-cycle"
QUESTION = (
    "Pool NHANES 2015-2016 and 2017-2018 in the NHANES multiple-cycles study. Use DEMO_I and DEMO_J. "
    "Return everyone aged 20 years or older with one row per (CYCLE, SEQN). Return only release (CYCLE), "
    "participant ID (SEQN), original age (RIDAGEYR) and original sex code (RIAGENDR). "
    "Inspect the cycle-specific demographics codebooks and show me the pooled dataset plan for approval. "
    "This is a data extract only. No weights, estimates or analysis."
)
FEEDBACK = (
    "Revise this dataset using the prior approved plan. Raise the minimum age to 40 years inclusive. "
    "Add original BMI (BMXBMI) from BMX_I for 2015-2016 and BMX_J for 2017-2018. Keep every eligible "
    "demographics participant using a left join on SEQN within each cycle. Leave missing BMI null. "
    "Keep CYCLE, SEQN, RIDAGEYR and RIAGENDR. Keep the prior dataset pending while I review the "
    "replacement. Show me the revised pooled plan for approval before extracting. No analysis."
)


def sha256(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def reference_frame(cache, revised):
    """Read original XPORT bytes with pandas' SAS reader, independent of the MCP exporter."""
    import pandas as pd

    frames = []
    for cycle, suffix in RELEASES.items():
        def read(component):
            return pd.read_sas(cache / cycle / f"{component}_{suffix}.xpt", format="xport")

        demo = read("DEMO")
        eligible = demo.loc[demo.RIDAGEYR.ge(40 if revised else 20), DEMOGRAPHICS].copy()
        assert len(eligible) and eligible.SEQN.is_unique and eligible.SEQN.notna().all(), cycle
        if revised:
            observed_bmi = read("BMX")[["SEQN", "BMXBMI"]]
            eligible = eligible.merge(observed_bmi, how="left", on="SEQN", validate="one_to_one")
        eligible.insert(0, "CYCLE", cycle)
        frames.append(eligible)
    return pd.concat(frames, ignore_index=True)


def physical_column(field, mappings):
    """Resolve the selected logical field through both approved physical mappings."""
    assert field["source"] == SOURCE, field
    resolved = set()
    for mapping in mappings:
        entry = mapping["tables"].get(field["table"], {})
        physical = entry.get("columns", {}).get(field["column"])
        component = "BMX" if physical == "BMXBMI" else "DEMO"
        assert entry.get("table") == f"{component}_{RELEASES[mapping['cycle']]}", field
        assert physical in [*DEMOGRAPHICS, "BMXBMI"], field
        resolved.add(physical)
    assert len(resolved) == 1, (field, resolved)
    return resolved.pop()


def verify_frame(observed, expected, lineage, mappings):
    import pandas as pd

    assert sorted(m["cycle"] for m in mappings) == sorted(RELEASES)
    assert observed.columns.is_unique and set(observed) == set(lineage)
    assert lineage.get("CYCLE", {}).get("derivation"), "Missing release lineage"
    aliases = {"CYCLE": "CYCLE"}
    for output in observed:
        if output != "CYCLE":
            fields = lineage[output].get("source_fields", [])
            assert len(fields) == 1, (output, fields)
            aliases[output] = physical_column(fields[0], mappings)
    assert sorted(aliases.values()) == sorted(expected.columns), aliases
    keys = ["CYCLE", "SEQN"]
    actual = observed.rename(columns=aliases).loc[:, expected.columns]
    assert set(actual.CYCLE) == set(RELEASES)
    assert actual[keys].notna().all().all() and not actual.duplicated(keys).any()
    pd.testing.assert_frame_equal(
        actual.sort_values(keys).reset_index(drop=True), expected.sort_values(keys).reset_index(drop=True),
        check_dtype=False, check_exact=True,
    )


def verify_sources(cache, details, previous=None):
    expected = {(cycle, f"DEMO_{suffix}"): DEMOGRAPHICS for cycle, suffix in RELEASES.items()}
    if previous is not None:
        expected.update({(cycle, f"BMX_{suffix}"): ["SEQN", "BMXBMI"] for cycle, suffix in RELEASES.items()})
    calls = [(c["cycle"], c["arguments"]["table"], c["tool"]) for c in details["calls"]]
    assert sorted(calls) == sorted((*key, "export_source") for key in expected), calls
    assert sorted((s["cycle"], s["table"]) for s in details["sources"]) == sorted(expected)
    hashes = {}
    for source in details["sources"]:
        cycle, table = source["cycle"], source["table"]
        key = f"{cycle}/{table}"
        assert sorted(source["columns"]) == sorted(expected[cycle, table]), source
        paths = {name: cache / cycle / f"{table}.{ext}" for name, ext in
                 [("xpt_sha256", "xpt"), ("codebook_sha256", "htm")]}
        assert all(p.is_file() and not p.is_symlink() for p in paths.values()), paths
        hashes[key] = {name: sha256(path) for name, path in paths.items()}
        assert all(source[name] == value for name, value in hashes[key].items()), key
        acquisition = source["acquisition"]
        if previous is not None and table.startswith("DEMO_"):
            assert hashes[key] == previous[key], f"Changed demographics source {key}"
            assert acquisition == {"kind": "upstream_cache", "filename": table + ".xpt"}, acquisition
        else:
            assert acquisition["kind"] == "cdc_download", acquisition
            url = urlsplit(acquisition["url"])
            assert url.scheme == "https" and ((url.hostname or "").endswith(".cdc.gov") or url.hostname == "cdc.gov")
            assert Path(url.path).name.casefold() == table.lower() + ".xpt", acquisition
    return hashes


def verify_code(rendered, api, review, saved):
    ref = review["view"]["provenance"]["extraction_code"]
    assert api["code_artifact"] == {"kind": "extraction_code", **ref} == identity(saved)
    assert saved["status"] == "approved"
    assert (api["dataset_id"], api["dataset_version"]) == (review["artifact"]["id"], review["artifact"]["version"])
    content = saved["content"]
    assert api["language"] == content["language"] == "python"
    assert rendered and rendered == content["code"] == api["code"], "Code used differs from the saved program"
    digest = hashlib.sha256(rendered.encode("utf-8")).hexdigest()
    assert digest == content["code_sha256"] == content["execution"]["code_sha256"] == api["code_sha256"]


def verify_plan(plan, selected, revised):
    """Probe the reviewed age predicate at every published age with synthetic data only."""
    import duckdb
    import pandas as pd
    from epi_agent.nhanes_mcp.transform import filters_sql

    mappings = plan["cycle_mappings"]
    assert plan["study_id"] == STUDY and sorted(m["cycle"] for m in mappings) == sorted(RELEASES)
    assert not any(plan.get(key) for key in ("unresolved", "pool_derivations", "reductions"))
    required = plan["required_fields"]
    assert len(required) == 1 and physical_column(required[0], mappings) == "SEQN"
    fields = [field for concept in plan["concepts"] for field in concept["fields"]]
    outputs = {physical_column(field, mappings): field for field in fields}
    assert len(outputs) == len(fields) and set(outputs) == ({"RIDAGEYR", "RIAGENDR", "BMXBMI"} if revised
                                                           else {"RIDAGEYR", "RIAGENDR"})
    assert set(selected) == {"::".join(f[key] for key in ("source", "table", "column")) for f in fields}
    joins = plan.get("operations", [])
    assert len(joins) == int(revised)
    if revised:
        join, = joins
        assert join["name"].lower() == "join" and join["join_type"] == "left"
        assert (join["left_table"], join["right_table"]) == (required[0]["table"], outputs["BMXBMI"]["table"])
        assert join["key_pairs"] == [{"left_column": "SEQN", "right_column": "SEQN"}]
    age = outputs["RIDAGEYR"]
    table, column = age["table"], age["column"]
    expr, refs = filters_sql(plan["filters"], SOURCE, {table: {"fields": {column: {}}}}, aliases={table: "ages"})
    assert refs == {(table, column)}, "Eligibility must use the reviewed age field"
    probe = pd.DataFrame({column: [*range(81), None], "expected_age_probe": [*range(81), None]})
    with duckdb.connect(config={"threads": 1, "enable_external_access": False}) as connection:
        connection.register("ages", probe)
        observed = connection.execute(f"SELECT expected_age_probe FROM ages WHERE {expr} ORDER BY 1").fetchall()
    assert observed == [(n,) for n in range(40 if revised else 20, 81)], "Reviewed age eligibility differs"


def prepare_environment(_args, environment, out):
    from epi_agent.nhanes_mcp.cycles import releases
    from epi_agent.nhanes_mcp.provider import bind_studies, source_for
    from study_package.registry import discover_studies, load_registry

    environment["EPI_NHANES_MCP_CYCLES"] = "all"
    cache = Path(environment["NHANES_MCP_CACHE"])
    studies = Path(environment["REPORT_AGENT_STUDY_ROOT"]) / "studies"
    assert environment["EPI_NHANES_MCP_ONLY"] == "1" and not environment["NHANES_MCP_DATA_DIR"]
    assert cache == out / "cache" and not any(cache.iterdir())
    installed = discover_studies(studies)
    assert not load_registry(studies).active and not installed.values
    bindings = bind_studies(installed, environment)
    assert set(bindings.ids) == {STUDY, *("nhanes-" + cycle for cycle in releases())}
    for study in bindings.values:
        src = source_for(study)
        assert src and src.cache == cache and src.data_dir is None
        assert set(study.data_sources) == {src.source_id} and study.catalog is None
    record(out / "startup-bindings.json", {"bindings": bindings.ids, "cache": str(cache),
        "configured_cycles": "all", "initial_cache_entries": [], "operator_data_dir": None})


def participant_files(out):
    """Fingerprint inputs and private extraction files on both sides of the feedback pause."""
    return {str(p.relative_to(out)): sha256(p) for root in ("study", "cache", "runtime")
            for p in (out / root).rglob("*") if p.suffix.lower() in {".xpt", ".parquet"} and p.is_file()}


def review_code(page, conversation, out, label, review, store):
    from playwright.sync_api import expect

    panel = page.get_by_role("region", name="Review extracted dataset")
    section = panel.locator("details").filter(has=page.locator("summary", has_text="Code used"))
    section.locator("summary").click()
    expect(section.get_by_role("button", name="Copy code")).to_be_visible(timeout=conversation.remaining_ms())
    rendered = section.locator("figure.code-block-python code.code-block-plain-text").text_content()
    (out / f"{label}-displayed.py").write_bytes(rendered.encode("utf-8"))
    code_ref = review["view"]["provenance"]["extraction_code"]
    saved = store.require(code_ref["id"]).model_dump(mode="json")
    path = conversation.thread_path(f"/datasets/{review['artifact']['id']}/provenance")
    api = conversation.get(path).json()
    record(out / f"{label}-provenance-api.json", api)
    verify_code(rendered, api, review, saved)
    page.screenshot(path=str(out / f"{label}-code.png"), timeout=3000)
    return saved


def verify_private_receipt(thread_root, saved):
    matches = []
    for path in (thread_root / "nhanes-jobs").glob("*.json"):
        receipt = json.loads(path.read_bytes())
        content = receipt["artifact"]["content"]
        if content["id"] == saved["id"]:
            assert receipt["artifact"]["kind"] == "extraction_code"
            assert receipt["plan_content_sha256"] == saved["content"]["plan_content_sha256"]
            matches.append(content)
    assert matches == [saved], "Private execution receipt differs from the checkpoint"


def verify_pending(page, conversation, out, label, store, review, draft, previous_hashes=None):
    from utils.dataset_artifacts import load_dataset_artifact
    from utils.user_storage import UserStorageLayout

    dataset = store.require(review["artifact"]["id"])
    assert artifact_identity(dataset) == identity(review["artifact"])
    assert dataset.kind == "subset" and dataset.status == "pending_review"
    assert store.snapshot().get("active_dataset_id") is None
    saved = review_code(page, conversation, out, label, review, store)
    provenance = dataset.content["provenance"]
    evidence = provenance["nhanes_mcp"]
    approved = store.require(evidence["plan_id"])
    assert approved.kind == "dataset_plan" and approved.status == "approved"
    assert approved.provenance["supersedes"] == draft.id and approved.version == draft.version + 1
    plan_ref = {"id": approved.id, "version": approved.version}
    assert plan_ref == review["view"]["provenance"]["plan"]
    assert (saved["content"]["plan_id"], saved["content"]["plan_version"]) == (approved.id, approved.version)
    assert evidence["plan_version"] == approved.version and evidence == saved["content"]["nhanes_mcp"]
    assert provenance["language"] == "python" and evidence["execution"]["code_sha256"] == saved["content"]["code_sha256"]
    assert evidence["cycle_mappings"] == approved.content["cycle_mappings"]
    assert evidence["codebooks"] == approved.content["source_codebooks"]
    revised = previous_hashes is not None
    hashes = verify_sources(out / "cache", evidence, previous_hashes)
    record(out / f"{label}-public-hashes.json", hashes)
    assert set(hashes) == set(evidence["codebooks"])
    for name, book_id in evidence["codebooks"].items():
        assert store.require(book_id).content["sha256"] == hashes[name]["codebook_sha256"]
    public_xpts = {p.relative_to(out / "cache").as_posix() for p in (out / "cache").rglob("*.xpt")}
    assert public_xpts == {key + ".xpt" for key in hashes}
    expected = reference_frame(out / "cache", revised)
    storage = UserStorageLayout(out / "runtime").thread(conversation.owner, conversation.thread)
    verify_private_receipt(storage.root, saved)
    frame, schema = load_dataset_artifact(dataset.content, runtime_root=storage)
    assert dataset.content["columns"] == list(frame) == saved["content"]["projection"]
    assert set(schema) == set(frame)
    assert review["view"]["dimensions"] == {"rows": len(expected), "columns": len(expected.columns)}
    verify_frame(frame, expected, provenance["output_column_sources"], evidence["cycle_mappings"])
    return dataset, approved, hashes


def verify_replacement(pending, original, replacement, revised_plan):
    prior = pending.require(original.id)
    assert prior.status == "pending_review" and prior.content == original.content and replacement.id != prior.id
    lineage = replacement.content["provenance"]
    assert (lineage["plan_id"], lineage["plan_version"]) == (revised_plan.id, revised_plan.version)
    feedback_ref = revised_plan.provenance["nhanes_revision_feedback"]
    feedback = pending.require(feedback_ref["id"])
    assert feedback.version == feedback_ref["version"] and feedback.kind == "dataset_review_feedback"
    assert (feedback.content["dataset_id"], feedback.content["dataset_version"]) == (prior.id, prior.version)
    assert feedback.content["feedback"] == FEEDBACK
    assert all(feedback.content[key] == prior.provenance[key] for key in
               ("plan_id", "plan_version", "extraction_code_id", "extraction_code_version"))


def exercise(page, conversation, out, stage, restart_api, *, on_approved_attachment=None):
    import pandas as pd
    from playwright.sync_api import expect

    def snapshot(label):
        return checkpoint_store(conversation.checkpoint, conversation.thread, out / f"{label}-checkpoint.json")

    def button(label):
        return page.get_by_role("button", name=label, exact=True)

    def pending_download(label, dataset):
        path = conversation.thread_path(f"/datasets/{dataset.id}/download")
        response = conversation.session.get(conversation.url + path, timeout=3)
        record(out / f"{label}-pending-download.json", {"dataset_id": dataset.id, "status": response.status_code})
        assert response.status_code == 404, "Pending dataset is downloadable"

    def plan_review(label, state, revised):
        review = state["active_interrupt"]
        store = snapshot(label)
        draft = store.require(review["artifact"]["id"])
        assert artifact_identity(draft) == identity(review["artifact"]) and draft.status == "draft"
        panel = page.get_by_role("region", name="Review dataset plan")
        verify_plan(draft.content, review["view"]["selected_fields"], revised)
        expect(panel.get_by_text(review["view"]["goal"], exact=True)).to_be_visible(timeout=conversation.remaining_ms())
        panel.get_by_role("button", name="All concepts", exact=True).click()
        page.screenshot(path=str(out / f"{label}.png"), timeout=3000)
        return store, draft

    record(out / "requests.json", {"initial": QUESTION, "dataset_feedback": FEEDBACK})
    options = conversation.get("/api/runtime/options").json()
    record(out / "runtime-options.json", options)
    assert any(model["id"] == MODEL and model["provider"] == "bedrock" for model in options["models"])
    page.get_by_label("Model", exact=True).select_option(MODEL)
    page.get_by_label(PROMPT_LABEL).fill(QUESTION)
    button("Send").click()
    conversation.wait_for_thread()
    initial_state = conversation.wait_review("dataset_plan_review", "initial-plan")
    assert initial_state["model_name"] == MODEL
    before, draft = plan_review("initial-plan", initial_state, False)
    assert_no_participant_data(out, initial_state, before, "initial-plan")
    stage("cold_initial_plan_reviewed", draft=artifact_identity(draft))
    button("Approve plan and extract").click()
    initial_review = conversation.wait_review("dataset_review", "initial-dataset",
                                               after=initial_state["active_interrupt"]["id"])["active_interrupt"]
    original_store = snapshot("initial-dataset")
    original, first_plan, first_hashes = verify_pending(
        page, conversation, out, "initial-dataset", original_store, initial_review, draft)
    pending_download("initial", original)
    original_code = original_store.require(initial_review["view"]["provenance"]["extraction_code"]["id"])
    inventory = participant_files(out)
    record(out / "initial-participant-files.json", inventory)
    stage("initial_python_dataset_verified", dataset=artifact_identity(original), initial_rows=original.content["row_count"])

    restart = restart_api()
    assert restart["stopped_pid"] != restart["started_pid"]
    page.reload(timeout=conversation.remaining_ms())
    history = page.get_by_role("region", name="Saved conversations", exact=True)
    saved_thread = history.locator("button.conversation-history-open-button")
    expect(saved_thread).to_have_count(1, timeout=conversation.remaining_ms())
    saved_thread.click()
    restored = conversation.wait_review("dataset_review", "restored-dataset")["active_interrupt"]
    assert restored["id"] == initial_review["id"] and restored["artifact"] == initial_review["artifact"]
    restored_store = snapshot("restored-dataset")
    assert restored_store.require(original.id) == original
    assert review_code(page, conversation, out, "restored-dataset", restored, restored_store) == original_code.model_dump(mode="json")
    assert participant_files(out) == inventory
    stage("owned_api_restart_preserved_pending_dataset_and_code", restart=restart)

    page.get_by_label("Feedback for the next dataset attempt").fill(FEEDBACK)
    button("Request revision").click()
    revised_state = conversation.wait_review("dataset_plan_review", "revised-plan", after=restored["id"])
    review_store, revised_draft = plan_review("revised-plan", revised_state, True)
    assert revised_draft.provenance["revision_of"] == artifact_identity(first_plan)
    feedback = review_store.require(revised_draft.provenance["nhanes_revision_feedback"]["id"])
    assert feedback.content["feedback"] == FEEDBACK
    assert (feedback.content["dataset_id"], feedback.content["dataset_version"]) == (original.id, original.version)
    assert review_store.require(first_plan.id) == first_plan and review_store.require(original.id) == original
    assert {d.id for d in review_store.list_artifacts(kind="subset")} == {original.id}
    assert participant_files(out) == inventory, "Participant files changed before revised plan approval"
    stage("feedback_requires_new_plan_approval", revised_draft=artifact_identity(revised_draft))
    button("Approve plan and extract").click()
    replacement_review = conversation.wait_review("dataset_review", "replacement-dataset",
                                                   after=revised_state["active_interrupt"]["id"])["active_interrupt"]
    pending = snapshot("replacement-dataset")
    replacement, revised_plan, _ = verify_pending(
        page, conversation, out, "replacement-dataset", pending, replacement_review, revised_draft, first_hashes)
    pending_download("replacement", replacement)
    verify_replacement(pending, original, replacement, revised_plan)
    lineage = replacement.content["provenance"]
    for path, digest in inventory.items():
        assert sha256(out / path) == digest, f"Predecessor file changed during replacement: {path}"
    stage("revised_python_dataset_and_cache_reuse_verified", replacement=artifact_identity(replacement),
          replacement_rows=replacement.content["row_count"])
    button("Approve").click()
    conversation.wait_done()
    approved = snapshot("approved")
    assert approved.require(replacement.id).status == "active" and approved.require(original.id).status == "superseded"
    assert approved.snapshot()["active_dataset_id"] == replacement.id
    assert not approved.list_artifacts(kind="analysis_run"), "The request called for extraction only"
    state = conversation.state()
    record(out / "approved-state.json", state)
    attachments = [(msg, a) for msg in state["conversation"] for a in msg["attachments"]
                   if a["id"] == replacement.id and a["relationship"] == "output"]
    assert attachments, "Approved replacement is missing from the conversation"
    message, attachment = attachments[-1]
    filename = attachment["filename"] or attachment["label"] or attachment["id"]
    download = page.locator(f"#message-{message['id']}").get_by_role("button", name=f"Download {filename}", exact=True)
    expect(download).to_be_enabled(timeout=conversation.remaining_ms())
    with page.expect_download(timeout=conversation.remaining_ms()) as event:
        download.click()
    csv = out / "replacement.csv"
    event.value.save_as(csv)
    response = conversation.get(conversation.thread_path(f"/datasets/{replacement.id}/download"))
    assert response.headers["Content-Type"].startswith("text/csv") and response.content == csv.read_bytes()
    downloaded = pd.read_csv(csv, float_precision="round_trip")
    assert list(downloaded) == replacement.content["columns"]
    verify_frame(downloaded, reference_frame(out / "cache", True),
                 lineage["output_column_sources"], lineage["nhanes_mcp"]["cycle_mappings"])
    stage("approved_replacement_csv_verified", csv_sha256=sha256(csv))
    if on_approved_attachment is not None:
        on_approved_attachment(page, conversation, out, stage, download, approved.require(replacement.id))


if __name__ == "__main__":
    main("nhanes_python_extraction", exercise_callback=exercise, initial_request=QUESTION,
         prepare_environment=prepare_environment, with_restart=True, require_empty=True)
