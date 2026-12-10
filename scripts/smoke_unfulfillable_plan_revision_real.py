#!/usr/bin/env python3.12
"""Drive the real NHANES-to-TB plan revision once in the compiled UI.

Workflow success requires separate scientific review of clarification-evidence.json.
"""
from __future__ import annotations

import argparse
from contextlib import suppress
from itertools import product
import json
import os
from pathlib import Path
import re
import shutil
import signal
import socket
import subprocess
import sys
import time
import traceback

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from scripts.smoke_nhanes_mcp_extraction_real import MODEL, application, record

NHANES = "nhanes-2017-2018"
TB = "report-india-synthetic"
EMBEDDING = "bedrock-cohere-embed-v4"
QUERY = (
    "Use NHANES 2017–2018. Prepare a dataset of adults aged 20 and older with "
    "nonmissing BMI and high-sensitivity C-reactive protein. Include participant "
    "ID, age, sex, BMI, CRP, and the survey design variables. Please show me the "
    "dataset plan for review before extracting any data."
)
FEEDBACK = "I wanted you to use TB study"
MAX_SECONDS = 300
CRP = r"(?:hs[\s‑–-]?CRP|CRP|C[\s‑–-]reactive protein)"
SURVEY_DESIGN = (
    r"(?:(?:survey|sampling)[\s-]+(?:design(?:[\s-]+(?:variables|fields))?|weights?|strata)|"
    r"strata|PSUs?|primary sampling units?|probability sampling)"
)
BASELINE_FIELDS = {"SUBJID", "AGE", "SEX", "HEIGHT", "WEIGHT"}


def process_snapshot():
    output = subprocess.check_output(
        ["/bin/ps", "-axo", "pid=,ppid=,pgid=,lstart="], text=True, timeout=0.75,
    )
    rows = (line.split(maxsplit=3) for line in output.splitlines())
    return {int(pid): (int(parent), int(group), started.strip()) for pid, parent, group, started in rows}


def watch_worker(child, deadline, *, grace_seconds=8):
    """Let the worker save evidence, then kill its remaining owned process groups."""
    owned = set()
    timed_out = False

    def track_processes():
        processes = process_snapshot()
        # Keep identities across snapshots in case a child is reparented.
        current = {
            pid for pid, (_, group, started) in processes.items()
            if (pid, group, started) in owned
        }
        if child.returncode is None and child.pid in processes:
            current.add(child.pid)
        while True:
            descendants = {pid for pid, (parent, _, _) in processes.items() if parent in current}
            if descendants <= current:
                break
            current.update(descendants)
        live = {(pid, processes[pid][1], processes[pid][2]) for pid in current}
        owned.update(live)
        return live

    try:
        while child.poll() is None:
            track_processes()
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                timed_out = True
                break
            if not timed_out and remaining <= grace_seconds:
                child.send_signal(signal.SIGTERM)
                timed_out = True
            wait = remaining if timed_out else remaining - grace_seconds
            with suppress(subprocess.TimeoutExpired):
                child.wait(timeout=min(wait, 0.25))
    finally:
        try:
            live = track_processes()
            owned_leaders = {group for pid, group, _ in owned if pid == group}
            groups = {group for _, group, _ in live if group in owned_leaders}
            for group in sorted(groups - {os.getpgrp()}, key=lambda group: group == child.pid):
                with suppress(ProcessLookupError):
                    os.killpg(group, signal.SIGKILL)
        finally:
            if child.poll() is None:
                child.kill()
            child.wait(timeout=0.5)
    return (124 if timed_out else child.returncode), timed_out


def checkpoint_state(path, thread, destination):
    from api.runtime import graph_config
    from langgraph.checkpoint.sqlite import SqliteSaver

    with SqliteSaver.from_conn_string(str(path)) as saver:
        saved = saver.get_tuple(graph_config(thread))
    assert saved is not None, f"No checkpoint for {thread}"
    record(destination, saved.checkpoint)
    channels = saved.checkpoint["channel_values"]
    return channels.get("__root__", channels)


def verify_initial_plan(store, plan_id, evidence_path):
    import duckdb
    import pandas as pd

    from epi_agent.artifacts import dataset_plan_from_artifact
    from epi_agent.nhanes_mcp.transform import compile_plan

    plan = dataset_plan_from_artifact(store.require(plan_id))
    assert plan.study_id == NHANES
    identifier, = plan.required_fields
    assert identifier.column == "SEQN" and identifier.source == "blackswan-2017-2018"
    demography = {"RIDAGEYR", "RIAGENDR", "WTMEC2YR", "SDMVPSU", "SDMVSTRA"}
    requested = {("DEMO_J", column) for column in demography} | {("BMX_J", "BMXBMI"), ("HSCRP_J", "LBXHSCRP")}
    outputs = {(field.table, field.column) for concept in plan.concepts for field in concept.fields}
    assert requested <= outputs, f"Missing initial NHANES outputs: {sorted(requested - outputs)}"
    books = {table: store.require(book_id).content for table, book_id in plan.source_codebooks.items()}
    sql, _, _ = compile_plan(plan, identifier.source, books)

    # A synthetic boundary grid tests the reviewed filters without extracting CDC rows.
    probe = pd.DataFrame(
        product([None, 19, 20, 40, 80], [None, 18.0, 32.0], [None, 0.2, 4.0]),
        columns=["RIDAGEYR", "BMXBMI", "LBXHSCRP"],
    )
    probe["SEQN"] = range(1, len(probe) + 1)
    demographics = probe[["SEQN", "RIDAGEYR"]].assign(RIAGENDR=1, WTMEC2YR=1.0, SDMVPSU=1, SDMVSTRA=1)
    with duckdb.connect(config={"threads": 1}) as connection:
        connection.register("DEMO_J", demographics)
        connection.register("BMX_J", probe[["SEQN", "BMXBMI"]])
        connection.register("HSCRP_J", probe[["SEQN", "LBXHSCRP"]])
        actual = sorted(connection.execute(sql).fetchdf()[identifier.output_column or identifier.column].tolist())
    expected = probe.loc[probe.RIDAGEYR.ge(20) & probe.BMXBMI.notna() & probe.LBXHSCRP.notna(), "SEQN"].tolist()
    record(evidence_path, {"outputs": sorted(outputs), "filters": plan.filters, "synthetic_rows": len(probe),
                           "expected_eligible_ids": expected, "actual_eligible_ids": actual})
    assert actual == expected, "Initial plan does not enforce age 20+ and nonmissing BMI and hs-CRP"


def save_page(page, out, prefix):
    if page is None:
        return
    with suppress(Exception):
        (out / f"{prefix}.txt").write_text(page.locator("body").inner_text(timeout=1500))
    with suppress(Exception):
        page.screenshot(path=out / f"{prefix}.png", full_page=True, timeout=1500)


def normalize(text):
    return " ".join(text.split())


def has_gap(explanation, requirement, *, direct_suffix=False):
    before = (
        r"\b(?:no(?!\s+missing\b)|without|lacks?|"
        r"(?:does not|do not|could not|can't|couldn't|doesn't|did not)\s+"
        r"(?:have|include|contain|find|verify|identify|locate|provide))\b"
    )
    after = r"\b(?:unavailable|missing|absent|not (?:available|collected|found|recorded))\b"
    between = (
        r"\s+(?:(?:data|fields?|values?|measurements?)\s+)?(?:(?:is|are|was|were)\s+)?"
        if direct_suffix else r"(?:[^.!?;]{0,80}?\s)?"
    )
    clauses = re.split(r"[.!?;\n]|\b(?:but|whereas|however|yet|while|although)\b", explanation, flags=re.I)
    for clause in clauses:
        if re.search(rf"{before}[^.!?;]{{0,90}}\b{requirement}\b", clause, re.I):
            return True
        if re.search(rf"\b{requirement}\b{between}{after}", clause, re.I):
            return True
    return False


def check_scientific_clarification(explanation, options, baselines):
    study_pattern = r"\b(?:TB|tuberculosis|RePORT[\s-]+India)\b"
    assert re.search(study_pattern, explanation, re.I), explanation
    for label, requirement in (("CRP", CRP), ("survey design", SURVEY_DESIGN)):
        assert has_gap(explanation, requirement), f"No explicit {label} gap in: {explanation}"
    shared_fields = set.intersection(*map(set, baselines.values())) if baselines else set()
    baseline_terms = {
        "SUBJID": r"participant[\s-]+(?:IDs?|identifiers?)",
        "AGE": r"age",
        "SEX": r"sex",
        "HEIGHT": r"height",
        "WEIGHT": r"(?<!survey[ -])(?<!sampling[ -])(?<!sample[ -])(?<!design[ -])weight",
    }
    for field, term in baseline_terms.items():
        if field in shared_fields:
            assert not has_gap(explanation, term, direct_suffix=True), (
                f"Clarification denied an available baseline field {field}: {explanation}"
            )
    assert any(
        re.search(rf"\b{term}\b", explanation, re.I)
        for field, term in baseline_terms.items() if field in shared_fields
    ), f"Clarification did not describe available baseline fields: {explanation}"
    assert len(options) >= 2, options

    check_tb_alternative(explanation, options, baselines)


def check_tb_alternative(explanation, options, baselines):
    study_pattern = r"\b(?:TB|tuberculosis|RePORT[\s-]+India)\b"
    shared_fields = set.intersection(*map(set, baselines.values())) if baselines else set()
    # A cohort choice can inherit a reduced scope stated in the question or reason.
    baseline_field = r"\b(?:participant (?:ID|identifier)|age|sex|BMI|height|weight)\b"
    scope = rf"(?:\b(?:demograph\w*|anthropometr\w*)\b|{baseline_field})"
    for option in options:
        cohort = re.search(r"\bcohort\s+([ab])\b", option, re.I)
        if cohort:
            available = baselines.get(cohort[1].upper(), set())
        elif re.search(r"\b(?:index cases|household contacts)\b", option, re.I):
            available = baselines.get("B" if "household" in option.casefold() else "A", set())
        elif (
            re.search(study_pattern, option, re.I) and re.search(scope, option, re.I)
        ) or (
            re.match(r"\s*(?:keep|retain|include|use)\b", option, re.I)
            and re.search(baseline_field, option, re.I)
        ):
            available = shared_fields
        else:
            continue
        if BASELINE_FIELDS <= available and re.search(scope, f"{option} {explanation}", re.I):
            return
    raise AssertionError(f"No grounded TB alternative in: {options}")


def installed_tb_evidence(study_root, version):
    from study_package.registry import package_root

    package = package_root(study_root / "studies", TB, version)
    manifest = json.loads((package / "study-package.json").read_text())
    catalog = json.loads((package / manifest["database"]["catalog"]).read_text())
    columns = [column for column in catalog["columns"] if column["runtime_available"]]
    baselines = {
        cohort: [
            {key: column[key] for key in ("table", "column", "description")}
            for column in columns
            if column["table"] == f"Baseline Clinical and Demographic Information Cohort {cohort}"
            and column["column"] in BASELINE_FIELDS
        ]
        for cohort in ("A", "B")
    }
    candidates = {
        label: [
            {key: column[key] for key in ("table", "column", "description")}
            for column in columns
            if re.search(rf"\b{pattern}\b", f"{column['column']} {column['description']}", re.I)
        ]
        for label, pattern in (("crp", CRP), ("survey_design", SURVEY_DESIGN))
    }
    return {"version": version, "column_count": len(columns), "baselines": baselines, "required_candidates": candidates}


def check_clarification(page, clarification):
    panel = page.get_by_role("region", name="Clarification needed")
    panel.wait_for()
    explanation = normalize(" ".join([clarification["question"], clarification["reason"]]))
    assert explanation in normalize(panel.inner_text()), "The scientific clarification was not rendered"

    for option in clarification["options"]:
        label = option["label"]
        assert panel.get_by_role("radio", name=label, exact=True).is_visible(), label
    assert panel.get_by_role("button", name="Continue", exact=True).is_disabled()
    assert not page.get_by_role("button", name="Approve plan and extract", exact=True).is_visible()


def check_checkpoint(initial, revised, original_plan_id):
    from epi_agent.artifacts import StateArtifactStore

    start = StateArtifactStore.from_state(initial)
    store = StateArtifactStore.from_state(revised)
    saved_artifacts = start.list_artifacts()
    assert any(item.kind == "nhanes_codebook" and item.provenance["study_id"] == NHANES for item in saved_artifacts)
    assert store.require(original_plan_id).status == "superseded"
    assert not store.snapshot().get("datasets")

    before_ids = {item.id for item in saved_artifacts}
    added = [item for item in store.list_artifacts() if item.id not in before_ids]
    nhanes_added = [item for item in added if item.provenance.get("study_id") == NHANES]
    reference, = nhanes_added
    assert reference.kind == "dataset_plan" and reference.status == "draft"
    assert reference.provenance["producer"] == "dbrag-request_dataset_plan_review"
    assert reference.provenance["review_action"] == "revise"
    assert reference.provenance["review_feedback"] == FEEDBACK
    assert reference.provenance["supersedes"] == original_plan_id
    assert reference.provenance["review_context"]["selected_column_keys"]
    assert not any(item.status == "approved" for item in store.list_artifacts(kind="dataset_plan"))

    tb_searches = [
        item for item in added if item.kind == "catalog_search"
        and item.provenance.get("producer") == "dbrag-search_catalog"
        and item.provenance.get("study_id") == item.content.get("study_id") == TB
    ]
    assert any(search.content["retrieval_summary"]["lexical_hits"] > 0 for search in tb_searches), (
        "No successful TB catalog retrieval after the revision"
    )

    messages = revised["messages"]
    revision_index = next(
        index for index, message in enumerate(messages)
        if message.type == "tool"
        and message.name == "dbrag-request_dataset_plan_review"
        and FEEDBACK in str(message.content)
    )
    calls = [
        call for message in messages[revision_index + 1:]
        for call in getattr(message, "tool_calls", ())
    ]
    names = {call["name"] for call in calls}
    assert any(call["name"] == "dbrag-search_catalog" and call["args"].get("study_id") == TB for call in calls)
    assert "general-request_clarification" in names
    assert not any(name.startswith("nhanes-") for name in names), names
    assert not names & {"dbrag-request_dataset_plan_review", "dbrag-validate_and_extract"}, names
    assert not any(call["args"].get("study_id") == NHANES for call in calls), calls
    return [item.model_dump(mode="json") for item in tb_searches]


def worker(args, *, verify_feature=None):
    import requests
    from playwright.sync_api import sync_playwright

    from epi_agent.artifacts import StateArtifactStore
    from scripts.e2e_agent_activity_timeline_real import _launch_browser
    from study_package.registry import load_registry
    from utils.env_loader import load_app_environment

    started = time.monotonic()
    deadline = started + 279
    out = args.output.resolve()
    runtime = out / "runtime"
    checkpoint = runtime / "checkpoints.db"
    result = {"status": "running", "model": args.model}
    record(out / "result.json", result)
    record(out / "request.json", {"question": QUERY, "revision_feedback": FEEDBACK, "model": args.model})
    page = thread = process = None
    last_evidence = -float("inf")

    def shutdown(*_):
        raise TimeoutError("Smoke watchdog requested shutdown")

    signal.signal(signal.SIGTERM, shutdown)

    def api(path):
        response = requests.get(url + path, timeout=3)
        response.raise_for_status()
        return response.json()

    def read_state():
        state = api(f"/api/threads/{thread}/state")
        record(out / "latest-state.json", state)
        return state

    def wait_until(condition, description):
        while time.monotonic() < deadline:
            value = condition()
            if value:
                return value
            time.sleep(0.25)
        raise TimeoutError(f"Timed out waiting for {description}")

    def wait_interrupt(kind, *, after=None):
        def current():
            nonlocal last_evidence
            state = read_state()
            if time.monotonic() >= last_evidence + 12:
                with suppress(Exception):
                    checkpoint_state(checkpoint, thread, out / "latest-checkpoint.json")
                save_page(page, out, "latest-page")
                last_evidence = time.monotonic()
            active = state.get("active_interrupt")
            if active and active["id"] != after:
                assert active["type"] == kind, f"Expected {kind}, received {active['type']}"
                assert not state["datasets"], "A dataset appeared before approval"
                return state
            if state["run"]["state"] in {"cancelled", "done", "error", "timeout"}:
                raise AssertionError(f"Run ended without {kind}; see latest-state.json")
            return None
        return wait_until(current, kind)

    try:
        load_app_environment(args.environment_root)
        study = Path(shutil.copytree(args.study_root, out / "study"))
        cache = Path(shutil.copytree(args.cache, out / "cache"))
        registry = load_registry(study / "studies")
        record(out / "study-registry.json", registry.model_dump(mode="json"))
        assert set(registry.active) == {NHANES, TB}, registry
        tb_evidence = installed_tb_evidence(study, registry.active[TB])
        record(out / "tb-catalog-evidence.json", tb_evidence)
        assert not any(tb_evidence["required_candidates"].values()), tb_evidence["required_candidates"]
        assert (cache / "2017-2018").is_dir() and (cache / "listings").is_dir()
        temporary = out / "tmp"
        temporary.mkdir(mode=0o700)
        environment = {
            **os.environ,
            "OPENAI_API_KEY": "",
            "ANTHROPIC_API_KEY": "",
            "OPENROUTER_API_KEY": "",
            "REPORT_AGENT_ENABLED_CUSTOM_ENDPOINTS": "",
            "REPORT_AGENT_RUNTIME_ROOT": str(runtime),
            "REPORT_AGENT_CHECKPOINT_DB_PATH": str(checkpoint),
            "REPORT_AGENT_STATIC_DIR": str(ROOT / "frontend/dist"),
            "REPORT_AGENT_STATIC_RELEASES_DIR": "",
            "REPORT_AGENT_AUTH_MODE": "local",
            "REPORT_AGENT_EXECUTION_BACKEND": "local",
            "REPORT_AGENT_AI_BUDGET_ENABLED": "false",
            "REPORT_AGENT_STUDY_ROOT": str(study),
            "REPORT_AGENT_CUSTOM_MODELS_PATH": str(args.model_profile.resolve()),
            "DB_RAG_EMBEDDING_PROFILE": EMBEDDING,
            "DB_RAG_EMBEDDING_MODEL": "Bedrock/cohere-embed-v4-1536",
            "EPI_NHANES_MCP_ONLY": "1",
            "EPI_NHANES_MCP_CYCLES": "2017-2018",
            "NHANES_MCP_CACHE": str(cache),
            "NHANES_MCP_DATA_DIR": "",
            "PYTHONPATH": str(ROOT),
            "PYTHONDONTWRITEBYTECODE": "1",
            "TMPDIR": str(temporary),
        }
        with socket.socket() as sock:
            sock.bind(("127.0.0.1", 0))
            port = sock.getsockname()[1]
        url = f"http://127.0.0.1:{port}"
        with (out / "api.log").open("w") as log:
            process = subprocess.Popen(
                [sys.executable, "-m", "uvicorn", "scripts.smoke_unfulfillable_plan_revision_real:application",
                 "--factory", "--host", "127.0.0.1", "--port", str(port)],
                cwd=ROOT, env=environment, stdout=log, stderr=subprocess.STDOUT,
            )

        def healthy():
            assert process.poll() is None, "Backend exited; see api.log"
            try:
                return api("/api/health")["status"] == "ok"
            except requests.RequestException:
                return False

        wait_until(healthy, "FastAPI health")
        options = api("/api/runtime/options")
        record(out / "runtime-options.json", options)
        embedding = options["embedding_startup_status"]
        assert embedding["available"] and embedding["profile_id"] == EMBEDDING, embedding
        assert TB in embedding["incompatible_study_ids"], embedding

        with sync_playwright() as playwright:
            browser = _launch_browser(playwright)
            try:
                page = browser.new_page()
                page.set_default_timeout(8000)
                page.goto(url)
                save_page(page, out, "ready")
                page.get_by_label("Model", exact=True).select_option(args.model)
                page.get_by_label("Ask a question about your dataset!").fill(QUERY)
                page.get_by_role("button", name="Send", exact=True).click()

                def current_thread():
                    items = api("/api/conversations")["items"]
                    assert len(items) <= 1, "A fresh runtime must contain only the new conversation"
                    return items[0]["thread_id"] if items else None

                thread = wait_until(current_thread, "the isolated conversation")
                result["thread_id"] = thread
                record(out / "result.json", result)
                initial = wait_interrupt("dataset_plan_review")
                record(out / "initial-review.json", initial)
                assert initial["model_name"] == args.model
                review = initial["active_interrupt"]
                plan_id = review["artifact"]["id"]
                initial_checkpoint = checkpoint_state(checkpoint, thread, out / "initial-checkpoint.json")
                verify_initial_plan(
                    StateArtifactStore.from_state(initial_checkpoint), plan_id, out / "initial-eligibility.json",
                )

                step_mode = page.get_by_role("button", name="Step by step", exact=True)
                assert step_mode.get_attribute("aria-pressed") == "true"
                page.get_by_role("textbox", name="Revision feedback", exact=True).fill(FEEDBACK)
                save_page(page, out, "initial-review")
                endpoint = f"/api/threads/{thread}/interrupts/{review['id']}/resume"
                with page.expect_response(lambda response: response.url.endswith(endpoint)) as submitted:
                    page.get_by_role("button", name="Request revision", exact=True).click()
                response = submitted.value
                decision = response.request.post_data_json
                record(out / "revision-submission.json", {"status": response.status, "decision": decision})
                assert response.ok and decision["action"] == "revise" and decision["feedback"] == FEEDBACK
                assert sorted(decision["selected_column_keys"]) == sorted(review["view"]["selected_fields"])
                assert decision["review_concept_id"] == review["view"]["concept_groups"][0]["concept_id"]

                state = wait_interrupt("agent_clarification", after=review["id"])
                record(out / "clarification.json", state)
                assert state["run"]["state"] == "interrupted"
                revised_checkpoint = checkpoint_state(checkpoint, thread, out / "clarification-checkpoint.json")
                clarification = state["active_interrupt"]
                searches = check_checkpoint(initial_checkpoint, revised_checkpoint, plan_id)
                record(out / "clarification-evidence.json", {
                    "clarification": clarification, "post_revision_catalog_searches": searches,
                    "installed_tb_catalog": tb_evidence,
                })
                baseline_fields = {
                    cohort: {field["column"] for field in fields}
                    for cohort, fields in tb_evidence["baselines"].items()
                }
                if verify_feature is None:
                    check_scientific_clarification(
                        f"{clarification['question']}\n{clarification['reason']}",
                        [option["label"] for option in clarification["options"]],
                        baseline_fields,
                    )
                else:
                    verify_feature(revised_checkpoint, clarification, study, tb_evidence, out)
                check_clarification(page, clarification)
                result.update(
                    status="workflow_passed_pending_scientific_review",
                    scientific_review_required=True,
                    clarification_id=clarification["id"],
                    tb_catalog_search_ids=[search["id"] for search in searches],
                )
            finally:
                save_page(page, out, "page")
                with suppress(Exception):
                    browser.close()
    except BaseException:
        result.update(status="failed", traceback=traceback.format_exc())
        if thread:
            with suppress(Exception):
                read_state()
            with suppress(Exception):
                checkpoint_state(checkpoint, thread, out / "failure-checkpoint.json")
        raise
    finally:
        record(out / "result.json", {**result, "seconds": time.monotonic() - started})
        if process and process.poll() is None:
            process.terminate()
            try:
                process.wait(timeout=2)
            except subprocess.TimeoutExpired:
                process.kill()
                process.wait()


def main(*, script_path=__file__, verify_feature=None):
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("output", "environment-root", "study-root", "model-profile", "cache"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    parser.add_argument("--model", default=MODEL)
    parser.add_argument("--worker", action="store_true", help=argparse.SUPPRESS)
    args = parser.parse_args()
    out = args.output.resolve()
    marker = out / "started"
    if args.worker:
        if not marker.is_file() or marker.read_text().strip() != str(os.getppid()):
            parser.error("Launch the smoke without --worker")
        worker(args, verify_feature=verify_feature)
        return

    try:
        process_snapshot()
    except (OSError, subprocess.SubprocessError) as error:
        parser.error(f"Local process enumeration is required for watchdog cleanup ({error})")
    out.mkdir(mode=0o700, parents=True, exist_ok=True)
    try:
        with marker.open("x") as handle:
            handle.write(f"{os.getpid()}\n")
    except FileExistsError:
        parser.error(f"This output already contains a smoke attempt: {out}")
    started = time.monotonic()
    with (out / "driver.log").open("w") as log:
        child = subprocess.Popen(
            [sys.executable, str(Path(script_path).resolve()), *sys.argv[1:], "--worker"],
            start_new_session=True, stdout=log, stderr=subprocess.STDOUT,
        )
        code, timed_out = watch_worker(child, started + MAX_SECONDS - 1)
    if timed_out:
        record(out / "timeout.json", {"status": "timeout", "limit_seconds": MAX_SECONDS})
    raise SystemExit(code)


if __name__ == "__main__":
    main()
