#!/usr/bin/env python3.12
"""Verify the cold-cache NHANES MCP-only workflow through the real local UI once."""
from __future__ import annotations

import argparse
from contextlib import suppress
import hashlib
from itertools import product
import json
import math
import os
from pathlib import Path
import re
import signal
import socket
import subprocess
import sys
import time
import traceback
from urllib.parse import urlsplit

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from scripts.smoke_nhanes_mcp_extraction_real import MODEL, checkpoint_store, record

CYCLE = "2017-2018"
STUDY = f"nhanes-{CYCLE}"
SOURCE = f"blackswan-{CYCLE}"
TABLES = {"DEMO_J", "DIQ_J"}
SOURCE_TABLES = {
    "SEQN": TABLES,
    "RIDAGEYR": {"DEMO_J"},
    "DIQ010": {"DIQ_J"},
    "WTINT2YR": {"DEMO_J"},
    "SDMVSTRA": {"DEMO_J"},
    "SDMVPSU": {"DEMO_J"},
}
COLUMNS = tuple(SOURCE_TABLES)
MAX_SECONDS = 296
WORK_SECONDS = 273
PROMPT_LABEL = "Ask a question about your dataset!"


def verify_cdc_sources(sources, cache):
    """Reject provenance leaks before reading any XPT bytes."""
    assert sources, "Dataset has no NHANES source acquisition provenance"
    for source in sources:
        kind = source.get("acquisition", {}).get("kind")
        assert kind == "cdc_download", f"{source['table']} acquisition is {kind!r}, expected cdc_download"
    tables = [source["table"] for source in sources]
    assert sorted(tables) == sorted(TABLES), f"Unexpected source tables: {tables}"
    paths = {}
    for source in sources:
        table = source["table"]
        assert source["cycle"] == CYCLE, f"{table} acquisition has the wrong CDC cycle"
        url = urlsplit(source["acquisition"]["url"])
        host = url.hostname or ""
        assert url.scheme == "https" and (host == "cdc.gov" or host.endswith(".cdc.gov"))
        assert Path(url.path).name.casefold() == f"{table}.xpt".casefold()
        path = cache / CYCLE / f"{table}.xpt"
        assert path.is_file() and not path.is_symlink(), f"{table} downloaded XPT missing from the isolated cache"
        with path.open("rb") as stream:
            digest = hashlib.file_digest(stream, "sha256").hexdigest()
        assert digest == source["xpt_sha256"], f"{table} downloaded XPT hash disagrees with provenance"
        paths[table] = path
    return paths


def verify_plan_eligibility(store, review, minimum_age, maximum_age, evidence_path):
    """Test the exact reviewed plan on an in-memory grid of synthetic participants."""
    import duckdb
    import pandas as pd

    from epi_agent.artifacts import dataset_plan_from_artifact
    from epi_agent.nhanes_mcp.transform import compile_plan
    from epi_agent.protocol import ArtifactRef

    review_artifact = review["artifact"]
    plan_identity = identity(review_artifact)
    stored = store.require(ArtifactRef(**plan_identity))
    assert stored.status == review_artifact["expected_status"], f"Plan review status changed for {stored.id}"
    plan = dataset_plan_from_artifact(stored)
    assert plan.study_id == STUDY and set(plan.source_codebooks) == TABLES, "Expected pinned CDC demographics and diabetes codebooks"

    books = {}
    for table, book_id in plan.source_codebooks.items():
        book = store.require(book_id)
        assert book.kind == "nhanes_codebook" and book.status == "active", f"Inactive or invalid CDC codebook {book_id}"
        assert book.provenance.get("study_id") == STUDY and (book.content["cycle"], book.content["table"]) == (CYCLE, table), (
            f"Pinned codebook {book_id} does not match {STUDY}.{table}"
        )
        books[table] = book.content
    sql, _, _ = compile_plan(plan, SOURCE, books)

    probe = pd.DataFrame(
        product([*range(81), None], [1, 2, 3, 7, 9, None], [1, 2]),
        columns=["RIDAGEYR", "DIQ010", "RIAGENDR"],
    )
    probe["SEQN"] = range(1, len(probe) + 1)
    demographics = probe[["SEQN", "RIDAGEYR", "RIAGENDR"]].assign(WTINT2YR=1.0, SDMVSTRA=1, SDMVPSU=1)
    identifier = plan.required_fields[0]
    with duckdb.connect(config={"threads": 1}) as connection:
        connection.register("DEMO_J", demographics)
        connection.register("DIQ_J", probe[["SEQN", "DIQ010"]])
        actual = sorted(connection.execute(sql).fetchdf()[identifier.output_column or identifier.column].tolist())

    age_eligible = probe.RIDAGEYR.ge(minimum_age)
    if maximum_age is not None:
        age_eligible &= probe.RIDAGEYR.le(maximum_age)
    expected = probe.loc[age_eligible & probe.DIQ010.isin([1, 2, 3]), "SEQN"].tolist()
    missing = sorted(set(expected) - set(actual))
    unexpected = sorted(set(actual) - set(expected))
    record(evidence_path, {
        "plan": plan_identity,
        "pinned_codebooks": plan.source_codebooks,
        "tested_synthetic_participants": len(probe),
        "minimum_age": minimum_age,
        "maximum_age": maximum_age,
        "expected_participants": len(expected),
        "actual_participants": len(actual),
        "missing_synthetic_ids": missing,
        "unexpected_synthetic_ids": unexpected,
    })
    age_range = f"age {minimum_age} and older" if maximum_age is None else f"ages {minimum_age} through {maximum_age}"
    assert actual == expected, (
        f"Reviewed plan does not select {age_range} with valid diabetes responses on the synthetic probe "
        f"(expected {len(expected)}, selected {len(actual)}, {len(missing)} missing, {len(unexpected)} unexpected)"
    )


def expected_cohort(demographics, diabetes):
    """Independently implement the revised scientific request with pandas."""
    demo_fields = [column for column in COLUMNS if column != "DIQ010"]
    joined = demographics.loc[:, demo_fields].merge(
        diabetes.loc[:, ["SEQN", "DIQ010"]], on="SEQN", how="inner", validate="one_to_one",
    )
    eligible = joined.RIDAGEYR.between(40, 64) & joined.DIQ010.isin([1, 2, 3])
    reference = joined.loc[eligible, list(COLUMNS)].copy()
    # SAS XPORT readers can render an encoded zero as a tiny positive weight.
    reference["WTINT2YR"] = reference.WTINT2YR.mask(reference.WTINT2YR.abs() < 1e-30, 0.0)
    assert len(reference), "The CDC sources produced an empty reference cohort"
    return reference


def verify_cohort(observed, expected, output_column_sources):
    import pandas as pd

    assert observed.columns.is_unique, f"Duplicate saved column names: {list(observed.columns)}"
    assert set(output_column_sources) == set(observed.columns), "Source lineage must cover each saved column exactly"
    canonical_names = {}
    for alias in observed.columns:
        fields = output_column_sources[alias].get("source_fields", [])
        assert len(fields) == 1, f"{alias} must trace to one physical source"
        field = fields[0]
        column = field.get("column")
        assert field.get("source") == SOURCE and field.get("table") in SOURCE_TABLES.get(column, ()), (
            f"{alias} has an invalid physical source: {field}"
        )
        assert column not in canonical_names.values(), f"Duplicate physical column {column}"
        canonical_names[alias] = column
    assert set(canonical_names.values()) == set(COLUMNS), f"Unexpected physical dataset fields: {canonical_names}"
    canonical = observed.rename(columns=canonical_names)
    assert canonical.SEQN.notna().all() and canonical.SEQN.is_unique, "Expected exactly one canonical row per SEQN"
    actual = canonical.set_index("SEQN").sort_index().loc[:, list(COLUMNS[1:])]
    reference = expected.set_index("SEQN").sort_index().loc[:, list(COLUMNS[1:])]
    assert actual.index.tolist() == reference.index.tolist(), "Extracted participant IDs differ from the independent CDC cohort"
    pd.testing.assert_frame_equal(actual, reference, check_dtype=False, check_index_type=False, check_exact=True)


def verify_analysis_output(output, reference):
    expected = {
        "participants": len(reference),
        "diagnosed": int(reference.DIQ010.eq(1).sum()),
        "borderline": int(reference.DIQ010.eq(3).sum()),
        "mean_age": float(reference.RIDAGEYR.mean()),
    }
    number = r"[+-]?(?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d+)?"
    for label, value in expected.items():
        name = label.replace("_", r"[ \t_]+")
        pattern = rf"\s*{name}(?:[ \t]*[:=][ \t]*|[ \t]+)({number})\s*"
        matches = [match[1] for line in output.splitlines() if (match := re.fullmatch(pattern, line, re.IGNORECASE))]
        assert matches, f"Expected a numeric output line for {label}"
        tolerance = 1e-6 if label == "mean_age" else 0
        for match in matches:
            observed = float(match.replace(",", ""))
            assert math.isclose(observed, value, rel_tol=0, abs_tol=tolerance), f"{label}: observed {observed}, expected {value}"
    return expected


def isolated_environment(args, out):
    from study_package.registry import StudyRegistryFile, write_registry
    from utils.env_loader import load_app_environment

    load_app_environment(args.environment_root)
    cache, study, runtime, temporary = (out / name for name in ("cache", "study", "runtime", "tmp"))
    for directory in (cache, study, runtime, temporary):
        directory.mkdir(mode=0o700)
    write_registry(study / "studies", StudyRegistryFile())
    return {
        **os.environ,
        "OPENAI_API_KEY": "",
        "ANTHROPIC_API_KEY": "",
        "REPORT_AGENT_RUNTIME_ROOT": str(runtime),
        "REPORT_AGENT_CHECKPOINT_DB_PATH": str(runtime / "checkpoints.db"),
        "REPORT_AGENT_STATIC_DIR": str(ROOT / "frontend/dist"),
        "REPORT_AGENT_STATIC_RELEASES_DIR": "",
        "REPORT_AGENT_AUTH_MODE": "local",
        "REPORT_AGENT_EXECUTION_BACKEND": "local",
        "REPORT_AGENT_AI_BUDGET_ENABLED": "false",
        "REPORT_AGENT_STUDY_ROOT": str(study),
        "REPORT_AGENT_CUSTOM_MODELS_PATH": str(args.model_profile.resolve()),
        "EPI_NHANES_MCP_ONLY": "1",
        "EPI_NHANES_MCP_CYCLES": CYCLE,
        "NHANES_MCP_CACHE": str(cache),
        "NHANES_MCP_DATA_DIR": "",
        "DB_RAG_EMBEDDING_PROFILE": "bedrock-cohere-embed-v4",
        "DB_RAG_EMBEDDING_MODEL": "Bedrock/cohere-embed-v4-1536",
        "PYTHONPATH": str(ROOT),
        "PYTHONDONTWRITEBYTECODE": "1",
        "TMPDIR": str(temporary),
    }


def record_bindings(environment, out):
    from epi_agent.nhanes_mcp.provider import bind_studies, metadata_only_study_ids, source_for
    from study_package.registry import discover_studies, load_registry

    study_root = Path(environment["REPORT_AGENT_STUDY_ROOT"]) / "studies"
    cache = Path(environment["NHANES_MCP_CACHE"])
    registry = load_registry(study_root)
    installed = discover_studies(study_root, metadata_only_study_ids=metadata_only_study_ids(environment))
    bindings = bind_studies(installed, environment)
    studies = []
    for study in bindings.values:
        source = source_for(study)
        studies.append({
            "study_id": study.study_id,
            "source_ids": sorted(study.data_sources),
            "db_rag_paths": study.db_rag_paths,
            "catalog_present": study.catalog is not None,
            "cycle": source.cycle if source else None,
            "cache": str(source.cache) if source else None,
            "operator_data_dir": source.data_dir if source else None,
        })
    initial = {
        "mcp_only": environment["EPI_NHANES_MCP_ONLY"],
        "configured_cycles": environment["EPI_NHANES_MCP_CYCLES"],
        "operator_data_dir_env": environment["NHANES_MCP_DATA_DIR"],
        "package_registry": registry.model_dump(mode="json"),
        "initial_cache_entries": sorted(str(path.relative_to(cache)) for path in cache.rglob("*")),
        "bindings": studies,
    }
    record(out / "startup-bindings.json", initial)
    assert not registry.active and not installed.values and not initial["initial_cache_entries"], initial
    assert studies == [{
        "study_id": STUDY, "source_ids": [SOURCE], "db_rag_paths": None, "catalog_present": False,
        "cycle": CYCLE, "cache": str(cache), "operator_data_dir": None,
    }], studies


def assert_no_participant_data(out, state, store, stage):
    files = sorted(
        str(path.relative_to(out))
        for directory in (out / "cache", out / "study", out / "runtime")
        for path in directory.rglob("*")
        if path.suffix.casefold() in {".xpt", ".parquet"}
    )
    dataset_ids = [item.id for item in store.list_artifacts(kind="subset")]
    evidence = {"participant_files": files, "api_datasets": state["datasets"], "checkpoint_dataset_ids": dataset_ids}
    record(out / f"{stage}-participant-files.json", evidence)
    assert not any(evidence.values()), f"Participant data was materialized before plan approval: {evidence}"


def identity(artifact):
    return {key: artifact[key] for key in ("id", "kind", "version")}


def artifact_identity(artifact):
    return {"id": artifact.id, "kind": artifact.kind, "version": artifact.version}


def exercise_workflow(page, conversation, scenario, out, stage):
    import pandas as pd
    import pyreadstat
    from playwright.sync_api import expect

    from epi_agent.datasets import resolve_dataset
    from epi_agent.protocol import ArtifactRef, ToolContext, ToolExecutionError
    from epi_agent.studies import StudyRegistry
    from utils.dataset_artifacts import load_dataset_artifact
    from utils.user_storage import UserStorageLayout

    def button(name):
        return page.get_by_role("button", name=name, exact=True)

    def sex_fields(review):
        return [
            item for group in review["view"]["concept_groups"] for item in group["columns"]
            if (item.get("source"), item.get("table"), item.get("column")) == (SOURCE, "DEMO_J", "RIAGENDR")
        ]

    def snapshot(name):
        return checkpoint_store(conversation.checkpoint, conversation.thread, out / f"{name}-checkpoint.json")

    def screenshot(name):
        page.screenshot(path=str(out / f"{name}.png"), timeout=3000)

    def send(text):
        prompt = page.get_by_label(PROMPT_LABEL)
        expect(prompt).to_be_enabled(timeout=conversation.remaining_ms())
        prompt.fill(text)
        expect(button("Send")).to_be_enabled(timeout=conversation.remaining_ms())
        button("Send").click()

    options = conversation.get("/api/runtime/options").json()
    record(out / "runtime-options.json", options)
    assert options["capabilities"]["python_execution"]["status"] == "available", options["capabilities"]
    assert options["capabilities"]["db_rag_dataset"]["status"] == "available", options["capabilities"]
    assert any(model["id"] == MODEL and model["provider"] == "bedrock" for model in options["models"])
    selector = page.get_by_label("Model", exact=True)
    selector.select_option(MODEL)
    expect(selector).to_have_value(MODEL)
    send(scenario["question"])
    conversation.wait_for_thread()

    initial_state = conversation.wait_review("dataset_plan_review", "initial-plan")
    initial = initial_state["active_interrupt"]
    assert initial_state["model_name"] == MODEL
    initial_store = snapshot("initial-plan")
    assert_no_participant_data(out, initial_state, initial_store, "initial-plan")
    verify_plan_eligibility(initial_store, initial, 20, None, out / "initial-plan-eligibility.json")
    optional, = sex_fields(initial)
    button("All concepts").click()
    checkbox = page.get_by_role("checkbox", name="DEMO_J · RIAGENDR", exact=True)
    expect(checkbox).to_be_checked()
    screenshot("initial-plan")
    checkbox.uncheck()
    expect(checkbox).not_to_be_checked()
    page.get_by_label("Revision feedback", exact=True).fill(scenario["plan_revision"])
    screenshot("deselected")
    stage("initial_plan_verified")
    button("Request revision").click()

    revised_state = conversation.wait_review("dataset_plan_review", "revised-plan", after=initial["id"])
    revised = revised_state["active_interrupt"]
    assert identity(revised["artifact"]) != identity(initial["artifact"]), "Plan revision reused the original plan artifact"
    assert optional["key"] not in revised["view"]["selected_fields"] and not sex_fields(revised)
    button("All concepts").click()
    expect(checkbox).to_have_count(0)
    screenshot("revised-plan")
    revised_store = snapshot("revised-plan")
    assert_no_participant_data(out, revised_state, revised_store, "revised-plan")
    verify_plan_eligibility(revised_store, revised, 40, 64, out / "revised-plan-eligibility.json")
    stage("revised_plan_verified")
    button("Approve plan and extract").click()

    dataset_state = conversation.wait_review("dataset_review", "dataset-review", after=revised["id"])
    pending = snapshot("pending-dataset")
    dataset = pending.require(ArtifactRef(**identity(dataset_state["active_interrupt"]["artifact"])))
    assert dataset.kind == "subset" and dataset.status == "pending_review"
    provenance = dataset.content.get("provenance", {})
    record(out / "dataset-provenance.json", provenance)
    details = provenance.get("nhanes_mcp", {})
    sources = verify_cdc_sources(details.get("sources", []), out / "cache")
    stage("cdc_acquisition_verified", sources=details["sources"])
    button("Approve").wait_for()
    screenshot("dataset-review")

    approved, = [plan for plan in pending.list_artifacts(kind="dataset_plan") if plan.status == "approved"]
    assert approved.provenance["supersedes"] == revised["artifact"]["id"]
    assert approved.version == revised["artifact"]["version"] + 1
    assert (details["plan_id"], details["plan_version"]) == (approved.id, approved.version)
    assert provenance["source"] == "nhanes_mcp" and details["cycle"] == CYCLE
    assert sorted((call["tool"], call["arguments"]["table"]) for call in details["calls"]) == [
        ("export_source", table) for table in sorted(TABLES)
    ]
    reference = expected_cohort(*(pyreadstat.read_xport(sources[table])[0] for table in ("DEMO_J", "DIQ_J")))
    storage = UserStorageLayout(out / "runtime").thread(conversation.owner, conversation.thread)
    observed, saved_schema = load_dataset_artifact(dataset.content, runtime_root=storage)
    record(out / "dataset-schema.json", saved_schema)
    assert set(saved_schema) == set(observed.columns), f"Saved schema disagrees with Parquet: {list(saved_schema)}"
    assert dataset.content["columns"] == list(observed.columns)
    verify_cohort(observed, reference, provenance["output_column_sources"])

    dataset_ref = artifact_identity(dataset)
    dataset_path = conversation.thread_path(f"/datasets/{dataset.id}")
    schema_response = conversation.get(dataset_path + "/schema").json()
    record(out / "dataset-schema-api.json", schema_response)
    assert schema_response["dataset_id"] == dataset.id and schema_response["schema"] == saved_schema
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
    stage("pending_dataset_verified", dataset=dataset_ref, rows=len(reference), columns=list(observed.columns))
    button("Approve").click()

    conversation.wait_done()
    approved_store = snapshot("approved-dataset")
    active, frame = resolve(approved_store)
    assert active.status == "active" and artifact_identity(active) == dataset_ref
    pd.testing.assert_frame_equal(frame, observed, check_exact=True)
    csv = conversation.get(dataset_path + "/download")
    (out / "dataset.csv").write_bytes(csv.content)
    assert csv.headers["Content-Type"].startswith("text/csv")
    downloaded = pd.read_csv(out / "dataset.csv", float_precision="round_trip")
    pd.testing.assert_frame_equal(downloaded, observed, check_dtype=False, check_exact=True)
    stage("active_dataset_verified")

    send(scenario["analysis_question"])
    analysis_state = conversation.wait_review("analysis_result_review", "analysis-review")
    review = analysis_state["active_interrupt"]
    pending_analysis = snapshot("pending-analysis")
    run_ref = identity(review["artifact"])
    run = pending_analysis.require(ArtifactRef(**run_ref))
    output = run.content["output_text"]
    (out / "analysis-stdout.txt").write_text(output, encoding="utf-8")
    figure_ref, = run.content["figures"]
    figure = pending_analysis.require(ArtifactRef(**figure_ref))
    figure_path = conversation.thread_path(f"/artifacts/{figure.id}")
    png = conversation.get(figure_path)
    (out / "pending-figure.png").write_bytes(png.content)

    assert run.kind == "analysis_run" and run.status == "pending_review"
    assert figure.kind == "figure" and figure.status == "pending_review"
    view = review["view"]
    assert view["method"] == run.content["method"] == "custom_python"
    assert view["dataset"] == run.content["dataset"] == dataset_ref
    assert view["output_text"] == output and view["figures"] == [figure_ref]
    assert [artifact_identity(item) for item in pending_analysis.list_artifacts(kind="subset")] == [dataset_ref]
    assert png.headers["Content-Type"].startswith("image/png") and png.content.startswith(b"\x89PNG\r\n\x1a\n")
    img = page.get_by_role("img", name="Pending Python analysis figure", exact=True)
    expect(img).to_be_visible(timeout=conversation.remaining_ms())
    page.wait_for_function(
        """() => {
            const img = document.querySelector('img[alt="Pending Python analysis figure"]');
            return img && img.complete && img.naturalWidth > 0 && img.naturalHeight > 0;
        }""",
        timeout=conversation.remaining_ms(),
    )
    screenshot("analysis-review")
    statistics = verify_analysis_output(output, reference)
    stage("pending_analysis_verified", analysis=run_ref, figure=figure_ref, statistics=statistics)
    button("Approve Results").click()

    conversation.wait_done()
    expect(button("Approve Results")).to_have_count(0, timeout=conversation.remaining_ms())
    published = snapshot("published-analysis")
    assert published.require(ArtifactRef(**run_ref)).status == "active"
    assert published.require(ArtifactRef(**figure_ref)).status == "active"
    assert published.require(ArtifactRef(**dataset_ref)).status == "active"
    completed = conversation.get(conversation.thread_path(f"/analysis-runs/{run.id}")).json()
    record(out / "published-analysis-api.json", completed)
    assert (completed["analysis_run_id"], completed["analysis_run_version"]) == (run.id, run.version)
    assert completed["dataset"] == dataset_ref and completed["figures"] == [figure_ref]
    assert completed["output_text"] == output
    published_png = conversation.get(figure_path)
    (out / "published-figure.png").write_bytes(published_png.content)
    assert published_png.headers["Content-Type"].startswith("image/png")
    assert published_png.content == png.content, "Published figure bytes changed during approval"
    screenshot("published-analysis")
    stage("published_analysis_verified")


class Conversation:
    def __init__(self, url, checkpoint, out, deadline):
        import requests
        from api.auth import LOCAL_REQUEST_IDENTITY

        self.url = url
        self.checkpoint = checkpoint
        self.out = out
        self.deadline = deadline
        self.thread = None
        self.owner = LOCAL_REQUEST_IDENTITY.owner_user_id
        self.session = requests.Session()
        self.session.trust_env = False
        self.session.headers["X-Epi-Session-ID"] = LOCAL_REQUEST_IDENTITY.session_id

    def remaining_ms(self):
        return max(1, int((self.deadline - time.monotonic()) * 1000))

    def get(self, path):
        response = self.session.get(self.url + path, timeout=3)
        response.raise_for_status()
        return response

    def thread_path(self, suffix):
        return f"/api/threads/{self.thread}{suffix}"

    def wait_until(self, condition, description):
        while time.monotonic() < self.deadline:
            value = condition()
            if value:
                return value
            time.sleep(.25)
        raise TimeoutError(f"Timed out waiting for {description}")

    def wait_for_thread(self):
        def thread_id():
            threads = self.get("/api/conversations").json()["items"]
            assert len(threads) <= 1, "The isolated UI created more than one conversation"
            return threads[0]["thread_id"] if threads else None
        self.thread = self.wait_until(thread_id, "the browser conversation")

    def state(self):
        state = self.get(self.thread_path("/state")).json()
        record(self.out / "latest-state.json", state)
        return state

    def wait_review(self, kind, filename, *, after=None):
        def current():
            state = self.state()
            review = state["active_interrupt"]
            if review and review["id"] != after:
                record(self.out / f"{filename}.json", state)
                assert review["type"] == kind, f"Expected {kind} but received {review['type']}"
                return state
            self.check_run(state)
            return None
        return self.wait_until(current, kind)

    def wait_done(self):
        def current():
            state = self.state()
            self.check_run(state)
            return state["run"]["state"] == "done" and state["active_interrupt"] is None
        self.wait_until(current, "run.state=done")

    @staticmethod
    def check_run(state):
        if state["run"]["state"] in {"error", "timeout", "cancelled"}:
            raise RuntimeError(f"Agent stopped with {state['run']['state']}; see latest-state.json")


def worker(args):
    started = time.monotonic()
    out = args.output.resolve()
    result = {"status": "running", "model": MODEL, "verified_stages": []}
    record(out / "result.json", result)

    def stage(name, **evidence):
        result["verified_stages"].append(name)
        result.update(evidence)
        record(out / "result.json", result)
        print(name, flush=True)

    process = conversation = None
    try:
        scenario = json.loads(args.scenario.read_text(encoding="utf-8"))
        assert all(isinstance(scenario.get(key), str) and scenario[key].strip() for key in (
            "question", "plan_revision", "analysis_question",
        )), "Scenario requires three nonempty scientific requests"
        record(out / "request.json", {"model": MODEL, **scenario})
        assert args.model_profile.is_file() and args.environment_root.is_dir()
        assert (ROOT / "frontend/dist/index.html").is_file(), "The compiled frontend is required"
        environment = isolated_environment(args, out)
        record_bindings(environment, out)

        import requests
        from playwright.sync_api import sync_playwright
        from scripts.e2e_agent_activity_timeline_real import _launch_browser

        with socket.socket() as sock:
            sock.bind(("127.0.0.1", 0))
            port = sock.getsockname()[1]
        conversation = Conversation(
            f"http://127.0.0.1:{port}", Path(environment["REPORT_AGENT_CHECKPOINT_DB_PATH"]),
            out, started + WORK_SECONDS,
        )

        with (out / "api.log").open("w", encoding="utf-8") as log:
            process = subprocess.Popen(
                [sys.executable, "-m", "uvicorn", "scripts.smoke_nhanes_mcp_extraction_real:application",
                 "--factory", "--host", "127.0.0.1", "--port", str(port)],
                cwd=ROOT, env=environment, stdout=log, stderr=subprocess.STDOUT,
            )

            def healthy():
                if process.poll() is not None:
                    raise RuntimeError(f"FastAPI exited with {process.returncode}; see api.log")
                try:
                    return conversation.get("/api/health").json()["status"] == "ok"
                except requests.RequestException:
                    return False

            conversation.wait_until(healthy, "production FastAPI startup")
            stage("api_started")
            with sync_playwright() as playwright:
                browser = _launch_browser(playwright)
                page = None
                try:
                    page = browser.new_page()
                    page.set_default_timeout(8000)
                    page.goto(conversation.url, timeout=min(8000, conversation.remaining_ms()))
                    exercise_workflow(page, conversation, scenario, out, stage)
                finally:
                    if page is not None:
                        with suppress(Exception):
                            (out / "page.txt").write_text(page.locator("body").inner_text(timeout=1500), encoding="utf-8")
                        with suppress(Exception):
                            (out / "page.html").write_text(page.content(), encoding="utf-8")
                        with suppress(Exception):
                            page.screenshot(path=str(out / "page.png"), timeout=1500)
                    with suppress(Exception):
                        browser.close()
        result["status"] = "passed"
    except BaseException:
        result.update(status="failed", traceback=traceback.format_exc())
        if conversation and conversation.thread:
            with suppress(Exception):
                conversation.state()
            with suppress(Exception):
                checkpoint_store(conversation.checkpoint, conversation.thread, out / "failure-checkpoint.json")
        raise
    finally:
        if conversation:
            result["thread_id"] = conversation.thread
            conversation.session.close()
        result["seconds"] = time.monotonic() - started
        record(out / "result.json", result)
        if process and process.poll() is None:
            process.terminate()
            try:
                process.wait(timeout=3)
            except subprocess.TimeoutExpired:
                process.kill()
                process.wait(timeout=1)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("output", "environment-root", "model-profile", "scenario"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    parser.add_argument("--worker", action="store_true", help=argparse.SUPPRESS)
    args = parser.parse_args()
    out = args.output.resolve()
    if args.worker:
        marker = out / "started"
        if not marker.is_file() or marker.read_text(encoding="utf-8").strip() != str(os.getppid()):
            parser.error("Launch the smoke without --worker")
        worker(args)
        return

    out.mkdir(mode=0o700, parents=True, exist_ok=True)
    try:
        with (out / "started").open("x", encoding="utf-8") as marker:
            marker.write(f"{os.getpid()}\n")
    except FileExistsError:
        parser.error(f"This output already contains a smoke attempt: {out}")
    started = time.monotonic()
    with (out / "driver.log").open("w", encoding="utf-8") as log:
        child = subprocess.Popen(
            [sys.executable, str(Path(__file__).resolve()), *sys.argv[1:], "--worker"],
            start_new_session=True, stdout=log, stderr=subprocess.STDOUT,
        )
        try:
            try:
                code = child.wait(timeout=max(0, started + MAX_SECONDS - time.monotonic()))
            finally:
                with suppress(ProcessLookupError):
                    os.killpg(child.pid, signal.SIGKILL)
                child.wait()
        except subprocess.TimeoutExpired:
            record(out / "timeout.json", {
                "status": "timeout", "limit_seconds": MAX_SECONDS, "traceback": traceback.format_exc(),
            })
            raise SystemExit(124) from None
    if code:
        raise SystemExit(code)


if __name__ == "__main__":
    main()
