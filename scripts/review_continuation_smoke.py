"""Real browser checks for review explanations and revisions after final results."""
from __future__ import annotations

import argparse
from contextlib import ExitStack, suppress
import hashlib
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

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts.smoke_nhanes_mcp_only_real import (
    Conversation,
    artifact_identity,
    assert_no_participant_data,
    identity,
    isolated_environment,
    record_bindings,
)
from scripts.smoke_nhanes_mcp_extraction_real import MODEL, checkpoint_store, record, reserve_attempt, verify_worker_reservation
from scripts.smoke_unfulfillable_plan_revision_real import process_snapshot, watch_worker

MAX_SECONDS = 296
WORK_SECONDS = 273
QUESTION = "Using NHANES 2017-2018, extract one row per participant aged 20 or older with participant ID (SEQN), age (RIDAGEYR), and sex (RIAGENDR). No analysis yet. Show the dataset plan for my approval."
EXPLANATION = "Before I approve, explain what age represents and whether it is measured in years. Keep all selected fields and the age eligibility unchanged, then return to this plan review so I can approve it."
REVISION = "Revise the original dataset plan to include only participants aged 40 or older instead of 20 or older. Keep participant ID, age and sex as before. Propose the revised plan for my approval, preserving the previous dataset and analysis result."
COMPARISON_REVISION = (
    REVISION + " Save the new proposal first, then open the earlier approved plan and dataset metadata "
    "to compare their eligibility with the proposal before you present the new plan for review."
)


def followup_tool_order(messages, request, draft, prior, dataset):
    """Read actual requested calls and their completed tool messages in checkpoint order."""
    start = next((i for i in reversed(range(len(messages))) if messages[i].get("type") == "human"), None)
    assert start is not None and messages[start]["content"] == request, "Checkpoint is missing the follow-up request"
    ordered = []
    pending = {}
    for message in messages[start + 1:]:
        for call in message.get("tool_calls", []):
            assert call["id"] not in pending, "Concurrent calls share a tool-call ID"
            entry = {
                "id": call["id"], "name": call["name"], "arguments": call["args"],
                "result_status": None, "artifacts": [],
            }
            ordered.append(entry)
            pending[call["id"]] = entry
        if message.get("type") == "tool":
            entry = pending.pop(message["tool_call_id"])
            entry.update(result_status=message["status"], artifacts=message.get("artifact") or [])

    saved = next((i for i, call in enumerate(ordered) if call["name"] == "dbrag-save_dataset_plan"
                  and call["result_status"] == "success" and draft in call["artifacts"]), None)
    assert saved is not None, "No successful follow-up save returned the reviewed draft"
    opened = [
        ref for call in ordered[saved + 1:] if call["name"] == "dbrag-open_artifact" and call["result_status"] == "success"
        for ref in call["artifacts"]
    ]
    return {
        "calls": ordered,
        "predecessor_plan_opened_after_save": prior in opened,
        "predecessor_dataset_opened_after_save": dataset in opened,
        "predecessor_plan_and_dataset_opened_after_save": prior in opened and dataset in opened,
    }


def record_result(out, result):
    pending = out / "result.tmp"
    record(pending, result)
    pending.replace(out / "result.json")


def explains_age(text):
    # Require a definition and units in the answer itself. The saved text is
    # also reviewed for scientific accuracy before declaring the smoke passed.
    statements = [
        sentence for sentence in re.split(r"(?<=[.!?])\s+|\n+", text)
        if not sentence.endswith("?") and not re.search(
            r"\b(?:(?:will|can|could|would)\s+(?:explain|describe|clarify)|"
            r"after (?:you approve|approval)|once you approve|whether|not (?:measured|reported|recorded))\b",
            sentence, re.I,
        )
    ]
    units = r"\bin\s+(?:(?:whole|full|completed|integer)\s+)*years\b"
    return (
        any(
            re.search(r"\b(?:age|RIDAGEYR)\b", sentence, re.I)
            and (
                re.search(r"\b(?:how old|chronological age|screened|screening|interview(?:ed)?|survey date)\b", sentence, re.I)
                or re.search(rf"\b(?:is|represents|records|reports|measured|expressed|given)\b.*{units}", sentence, re.I)
            )
            for sentence in statements
        )
        and any(re.search(units, sentence, re.I) for sentence in statements)
    )


def verify_explanation(raw, state, *, after_sequence):
    assert state["active_interrupt"] and state["active_interrupt"]["type"] == "dataset_plan_review", "No plan review is open"
    assert raw.get("final_response") is None, "Explanation was delivered only as a final answer"
    answers = [
        event for event in raw["artifacts"].get("conversation_events", [])
        if event.get("type") == "assistant" and event.get("status") == "commentary"
        and event.get("seq", 0) > after_sequence and explains_age(event["text"])
    ]
    assert answers, "No new commentary defines the age field and its units"
    answer = answers[-1]
    assert answer.get("event_id") and any(
        message["id"] == answer["event_id"] and message["role"] == "assistant"
        and message["text"] == answer["text"].strip()
        for message in state["conversation"]
    ), "The new commentary event is missing from the conversation projection"
    return answer


def review_goal_text(review, draft):
    goal = draft["content"]["goal"]
    display = review["view"]["goal"]
    assert display == goal or display.startswith(goal + "\n"), "Review omits the saved draft goal"
    return display


def verify_proposal(original, current, draft, raw, *, request, after_sequence):
    assert current == original, "The proposal changed the original approved plan"
    assert draft["status"] == "draft" and draft["version"] == original["version"] + 1
    assert draft["id"] != original["id"]
    assert draft["provenance"].get("revision_of") == identity(original)
    user = next((
        event for event in reversed(raw["artifacts"]["conversation_events"])
        if event.get("type") == "user"
    ), {})
    assert (
        user.get("actor_role") == "user" and user.get("seq", 0) > after_sequence
        and user.get("event_id") and user.get("user_turn_hash") and user.get("text") == request
    ), "The latest recorded user event is not the submitted follow-up"
    assert draft["provenance"].get("revision_request") == {
        key: user[key] for key in ("event_id", "user_turn_hash", "text")
    }, "The proposal does not reference the exact recorded follow-up event"


def verify_analysis_review(run, review, dataset):
    assert run["kind"] == "analysis_run" and run["status"] == "pending_review"
    view = review["view"]
    content = run["content"]
    assert view["method"] == content["method"] == "custom_python", "The run did not use native Python"
    assert view["dataset"] == content["dataset"] == dataset, "The run used a different dataset"
    assert view["output_text"] == content["output_text"], "The result review omitted the run output"


def verify_completed_analysis(pending, completed, published, raw, state):
    assert completed["status"] == "active" and identity(completed) == identity(pending)
    content = completed["content"]
    assert content == pending["content"], "The analysis content changed during approval"
    assert (published["analysis_run_id"], published["analysis_run_version"]) == (pending["id"], pending["version"])
    for key in ("method", "dataset", "output_text", "figures", "tables"):
        assert published[key] == content[key], f"Published analysis differs in {key}"

    final = next((
        event for event in reversed(raw["artifacts"]["conversation_events"])
        if event.get("type") == "assistant" and event.get("status") == "done"
    ), {})
    assert final.get("event_id") and final.get("text", "").strip() and final["text"] == raw["final_response"]
    assert any(
        message["id"] == final["event_id"] and message["role"] == "assistant"
        and message["text"] == final["text"].strip()
        and any(
            attachment["id"] == completed["id"] and attachment["kind"] == "analysis_run"
            and attachment["relationship"] == "output"
            for attachment in message["attachments"]
        )
        for message in state["conversation"]
    ), "The completed answer did not publish the approved analysis run"


def extraction_evidence(out, store):
    artifacts = store.snapshot()
    files = {}
    for directory in (out / "cache", out / "study", out / "runtime"):
        for path in sorted(directory.rglob("*")):
            if not path.is_file():
                continue
            relative = path.relative_to(out)
            if path.suffix.casefold() in {".xpt", ".parquet"} or {"nhanes-jobs", ".persistence_attempts"}.intersection(relative.parts):
                with path.open("rb") as stream:
                    files[str(relative)] = hashlib.file_digest(stream, "sha256").hexdigest()
    return {
        "datasets": artifacts.get("datasets", {}),
        "active_dataset_id": artifacts.get("active_dataset_id"),
        "persistence_attempts": artifacts.get("dataset_persistence_attempts", {}),
        "validated_sql": {key: value for key, value in artifacts.get("files", {}).items() if value["kind"] == "validated_sql"},
        "extraction_files_sha256": files,
    }


def verify_eligibility(store, reference, minimum_age):
    import duckdb
    import pandas as pd
    from epi_agent.artifacts import dataset_plan_from_artifact
    from epi_agent.nhanes_mcp.transform import compile_plan
    from epi_agent.protocol import ArtifactRef

    stored = store.require(ArtifactRef(**reference))
    plan = dataset_plan_from_artifact(stored)
    fields = [*plan.required_fields, *(f for c in plan.concepts for f in c.fields)]
    assert {(f.table, f.column) for f in fields} == {("DEMO_J", col) for col in ("SEQN", "RIDAGEYR", "RIAGENDR")}
    books = {table: store.require(book).content for table, book in plan.source_codebooks.items()}
    sql, _, _ = compile_plan(plan, "blackswan-2017-2018", books)
    probe = pd.DataFrame({"SEQN": [1, 2, 3, 4, 5], "RIDAGEYR": [19, 20, 39, 40, 41], "RIAGENDR": [1, 2, 1, 2, 1]})
    identifier, = [f.output_column or f.column for f in fields if f.column == "SEQN"]
    with duckdb.connect(config={"threads": 1}) as connection:
        connection.register("DEMO_J", probe)
        actual = sorted(connection.execute(sql).fetchdf()[identifier].tolist())
    assert actual == probe.loc[probe.RIDAGEYR >= minimum_age, "SEQN"].tolist(), "The reviewed age eligibility differs from the request"


def exercise(page, conversation, out, mode, stage):
    from playwright.sync_api import expect
    from epi_agent.protocol import ArtifactRef
    from utils.dataset_artifacts import load_dataset_artifact
    from utils.user_storage import UserStorageLayout

    def button(name):
        return page.get_by_role("button", name=name, exact=True)

    def send(text):
        prompt = page.get_by_label("Ask a question about your dataset!")
        expect(prompt).to_be_enabled(timeout=conversation.remaining_ms())
        prompt.fill(text)
        button("Send").click()

    def snapshot(label):
        return checkpoint_store(conversation.checkpoint, conversation.thread, out / f"{label}-checkpoint.json")

    selector = page.get_by_label("Model", exact=True)
    expect(selector).to_be_enabled(timeout=conversation.remaining_ms())
    selector.select_option(MODEL)
    send(QUESTION)
    conversation.wait_for_thread()
    initial_state = conversation.wait_review("dataset_plan_review", "initial-plan")
    initial = initial_state["active_interrupt"]
    initial_store = snapshot("initial-plan")
    assert_no_participant_data(out, initial_state, initial_store, "initial-plan")
    reference = identity(initial["artifact"])
    verify_eligibility(initial_store, reference, 20)
    initial_content = initial_store.require(ArtifactRef(**reference)).content
    stage("initial_plan_reviewed")

    if mode == "explanation":
        sequence = max(e["seq"] for e in initial_store.snapshot()["conversation_events"])
        page.get_by_label("Revision feedback", exact=True).fill(EXPLANATION)
        button("Request revision").click()
        state = conversation.wait_review("dataset_plan_review", "explained-plan", after=initial["id"])
        store = snapshot("explained-plan")
        assert_no_participant_data(out, state, store, "explained-plan")
        raw = json.loads((out / "explained-plan-checkpoint.json").read_text())
        answer = verify_explanation(raw, state, after_sequence=sequence)
        revised = state["active_interrupt"]["artifact"]
        assert store.require(ArtifactRef(**identity(revised))).content == initial_content
        button("All concepts").click()
        expect(button("Approve plan and extract")).to_be_visible(timeout=conversation.remaining_ms())
        bubble = page.locator(f"#message-{answer['event_id']}").get_by_role("group", name="assistant message content")
        expect(bubble).to_be_visible(timeout=conversation.remaining_ms())
        rendered = bubble.inner_text(timeout=conversation.remaining_ms())
        record(out / "visible-explanation.json", {"event": answer, "rendered_text": rendered})
        assert explains_age(rendered), "The new commentary bubble does not render the explanation"
        page.screenshot(path=str(out / "explanation-before-approval.png"), timeout=3000)
        stage("explanation_visible_while_review_pending", scientific_review_required=True)
        return

    button("All concepts").click()
    button("Approve plan and extract").click()
    dataset_state = conversation.wait_review("dataset_review", "initial-dataset", after=initial["id"])
    button("Approve").click()
    conversation.wait_done()
    approved = snapshot("initial-approved")
    original_plan, = [p for p in approved.list_artifacts(kind="dataset_plan") if p.status == "approved"]
    dataset_ref = identity(dataset_state["active_interrupt"]["artifact"])
    dataset = approved.require(ArtifactRef(**dataset_ref))
    assert dataset.status == "active"
    details = dataset.content["provenance"]["nhanes_mcp"]
    assert details["sources"] and all(s["acquisition"]["kind"] == "cdc_download" for s in details["sources"])
    storage = UserStorageLayout(out / "runtime").thread(conversation.owner, conversation.thread)
    original_frame, _ = load_dataset_artifact(dataset.content, runtime_root=storage)
    sources = dataset.content["provenance"]["output_column_sources"]
    age, = [name for name, lineage in sources.items() if any(f["column"] == "RIDAGEYR" for f in lineage["source_fields"])]
    assert original_frame[age].min() >= 20
    send("Using only the approved dataset, run native Python to report the unweighted participant count and arithmetic mean age rounded to two decimals. Use saved field lineage to identify age. Do not produce a plot or regression. Show the result for my approval.")
    result_state = conversation.wait_review("analysis_result_review", "initial-analysis")
    result_review = result_state["active_interrupt"]
    result_ref = identity(result_review["artifact"])
    pending_result = snapshot("initial-analysis").require(ArtifactRef(**result_ref)).model_dump(mode="json")
    verify_analysis_review(pending_result, result_review, dataset_ref)
    numbers = [float(n) for n in re.findall(r"\d+(?:\.\d+)?", pending_result["content"]["output_text"].replace(",", ""))]
    assert float(len(original_frame)) in numbers, "Analysis participant count is incorrect"
    assert any(math.isclose(value, float(original_frame[age].mean()), abs_tol=.006) for value in numbers), "Analysis mean age is incorrect"
    button("Approve Results").click()
    conversation.wait_done()
    completed = snapshot("completed-result")
    completed_raw = json.loads((out / "completed-result-checkpoint.json").read_text())
    completed_state = conversation.state()
    record(out / "completed-result.json", completed_state)
    original_result = completed.require(ArtifactRef(**result_ref)).model_dump(mode="json")
    original_dataset = completed.require(ArtifactRef(**dataset_ref)).model_dump(mode="json")
    assert original_dataset == dataset.model_dump(mode="json"), "The original dataset changed during analysis"
    approved_plan = completed.require(ArtifactRef(**artifact_identity(original_plan))).model_dump(mode="json")
    assert approved_plan == original_plan.model_dump(mode="json"), "The original plan changed during analysis"
    completed_api_path = conversation.thread_path(f"/analysis-runs/{result_ref['id']}")
    completed_api = conversation.get(completed_api_path).json()
    record(out / "completed-analysis-api.json", completed_api)
    verify_completed_analysis(pending_result, original_result, completed_api, completed_raw, completed_state)
    original_extraction = extraction_evidence(out, completed)
    record(out / "original-extraction-evidence.json", original_extraction)
    original_sequence = max(event["seq"] for event in completed_raw["artifacts"]["conversation_events"])
    stage("original_result_completed_and_approved", analysis=result_ref, dataset=dataset_ref)

    request = COMPARISON_REVISION if mode == "request_plan_completion" else REVISION
    send(request)
    state = conversation.wait_review("dataset_plan_review", "followup-plan")
    proposal_store = snapshot("followup-plan")
    proposal_raw = json.loads((out / "followup-plan-checkpoint.json").read_text())
    draft_ref = identity(state["active_interrupt"]["artifact"])
    draft = proposal_store.require(ArtifactRef(**draft_ref)).model_dump(mode="json")
    if mode == "request_plan_completion":
        order = followup_tool_order(proposal_raw["messages"], request, draft_ref, identity(approved_plan), dataset_ref)
        record(out / "followup-tool-order.json", order)
        stage("followup_tool_order_recorded",
              predecessor_reads_after_save=order["predecessor_plan_and_dataset_opened_after_save"])
        selected = [ref for ref in proposal_raw["current_turn_output_artifact_refs"] if ref["kind"] == "dataset_plan"]
        assert selected and selected[-1] == draft_ref, "Rendered review differs from the latest plan output"
        assert proposal_raw.get("final_response") is None
        panel = page.get_by_role("region", name="Review dataset plan")
        goal = review_goal_text(state["active_interrupt"], draft)
        expect(panel.get_by_text(goal, exact=True)).to_be_visible(timeout=min(8000, conversation.remaining_ms()))
    verify_proposal(
        approved_plan, proposal_store.require(ArtifactRef(**identity(approved_plan))).model_dump(mode="json"),
        draft, proposal_raw, request=request, after_sequence=original_sequence,
    )
    verify_eligibility(proposal_store, draft_ref, 40)
    assert proposal_store.require(ArtifactRef(**dataset_ref)).model_dump(mode="json") == original_dataset
    assert proposal_store.require(ArtifactRef(**result_ref)).model_dump(mode="json") == original_result
    followup_api = conversation.get(completed_api_path).json()
    record(out / "followup-completed-analysis-api.json", followup_api)
    assert followup_api == completed_api, "The public completed result changed during the follow-up"
    followup_extraction = extraction_evidence(out, proposal_store)
    record(out / "followup-extraction-evidence.json", followup_extraction)
    assert followup_extraction == original_extraction, "Extraction evidence changed before approval of the revised plan"
    button("All concepts").click()
    expect(button("Approve plan and extract")).to_be_visible(timeout=conversation.remaining_ms())
    page.screenshot(path=str(out / "post-result-revision-pending.png"), timeout=3000)
    stage("followup_draft_awaits_new_approval", draft=draft_ref)


class OwnedApi:
    """Manage only child handles created by this launcher's start function."""

    def __init__(self, start):
        self.start = start
        self.process = None

    def __enter__(self):
        self.process = self.start()
        return self

    def __exit__(self, *_):
        self.stop()

    def stop(self):
        if self.process is not None and self.process.poll() is None:
            self.process.terminate()
            try:
                self.process.wait(timeout=3)
            except subprocess.TimeoutExpired:
                self.process.kill()
                self.process.wait(timeout=1)

    def restart(self):
        assert self.process is not None and self.process.poll() is None, "Owned API is not running"
        previous = self.process.pid
        self.stop()
        self.process = self.start()
        return previous, self.process.pid


def worker(args, mode, *, exercise_callback=None, initial_request=None, prepare_environment=None, with_restart=False):
    out = args.output.resolve()
    started = time.monotonic()
    result = {"status": "running", "mode": mode, "model": MODEL, "provider_stubs": False, "verified_stages": []}
    record_result(out, result)
    conversation = None
    children = ExitStack()

    def stage(name, **evidence):
        result["verified_stages"].append(name)
        result.update(evidence)
        record_result(out, result)
        print(name, flush=True)

    def shutdown(*_):
        raise TimeoutError("Smoke watchdog requested shutdown")

    signal.signal(signal.SIGTERM, shutdown)
    try:
        import requests
        from playwright.sync_api import sync_playwright
        from scripts.e2e_agent_activity_timeline_real import _launch_browser

        environment = isolated_environment(args, out)
        if prepare_environment is None:
            record_bindings(environment, out)
        else:
            prepare_environment(args, environment, out)
        if exercise_callback is None:
            request = COMPARISON_REVISION if mode == "request_plan_completion" else REVISION
            requests_evidence = {"initial": QUESTION, "explanation": EXPLANATION, "revision": request}
        else:
            requests_evidence = {"initial": initial_request}
        record(out / "requests.json", requests_evidence)
        with socket.socket() as sock:
            sock.bind(("127.0.0.1", 0))
            port = sock.getsockname()[1]
        conversation = Conversation(f"http://127.0.0.1:{port}", Path(environment["REPORT_AGENT_CHECKPOINT_DB_PATH"]), out, started + WORK_SECONDS)
        with (out / "api.log").open("w", encoding="utf-8") as log:
            def start_api():
                return subprocess.Popen(
                    [sys.executable, "-m", "uvicorn", "scripts.smoke_nhanes_mcp_extraction_real:application",
                     "--factory", "--host", "127.0.0.1", "--port", str(port)],
                    cwd=ROOT, env=environment, stdout=log, stderr=subprocess.STDOUT,
                )

            def healthy():
                if api.process.poll() is not None:
                    raise RuntimeError(f"FastAPI exited with {api.process.returncode}; see api.log")
                try:
                    return conversation.get("/api/health").json()["status"] == "ok"
                except requests.RequestException:
                    return False

            def restart_api():
                old, new = api.restart()
                conversation.wait_until(healthy, "restarted FastAPI")
                return {"stopped_pid": old, "started_pid": new}

            api = children.enter_context(OwnedApi(start_api))
            conversation.wait_until(healthy, "FastAPI startup")
            stage("api_started")
            with sync_playwright() as playwright:
                browser = _launch_browser(playwright)
                page = None
                try:
                    page = browser.new_page()
                    page.set_default_timeout(8000)
                    page.goto(conversation.url, timeout=min(8000, conversation.remaining_ms()))
                    if exercise_callback is None:
                        exercise(page, conversation, out, mode, stage)
                    elif with_restart:
                        exercise_callback(page, conversation, out, stage, restart_api)
                    else:
                        exercise_callback(page, conversation, out, stage)
                finally:
                    if page is not None:
                        with suppress(Exception):
                            (out / "page.txt").write_text(page.locator("body").inner_text(timeout=1500))
                        with suppress(Exception):
                            (out / "page.html").write_text(page.content())
                        with suppress(Exception):
                            page.screenshot(path=str(out / "page.png"), timeout=1500)
                    with suppress(Exception):
                        browser.close()
        result["status"] = "workflow_passed_pending_scientific_review" if mode == "explanation" else "passed"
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
        try:
            record_result(out, result)
        finally:
            children.close()


def main(mode, *, exercise_callback=None, initial_request=None, prepare_environment=None,
         with_restart=False, require_empty=False):
    parser = argparse.ArgumentParser(description=initial_request or __doc__)
    for name in ("output", "environment-root", "model-profile"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    parser.add_argument("--worker", action="store_true", help=argparse.SUPPRESS)
    args = parser.parse_args()
    out = args.output.absolute()
    if args.worker:
        verify_worker_reservation(out)
        worker(args, mode, exercise_callback=exercise_callback, initial_request=initial_request,
               prepare_environment=prepare_environment, with_restart=with_restart)
        return
    started = time.monotonic()
    try:
        process_snapshot()
    except (OSError, subprocess.SubprocessError, ValueError) as error:
        parser.error(f"Local process enumeration is required for watchdog cleanup ({error})")
    try:
        reserve_attempt(out, require_empty=require_empty)
    except FileExistsError:
        parser.error(f"Choose a fresh evidence directory: {out}")
    with (out / "driver.log").open("w", encoding="utf-8") as log:
        child = subprocess.Popen([sys.executable, str(Path(sys.argv[0]).resolve()), *sys.argv[1:], "--worker"], start_new_session=True, stdout=log, stderr=subprocess.STDOUT)
        code, timed_out = watch_worker(child, started + MAX_SECONDS)
    if timed_out:
        result_path = out / "result.json"
        try:
            saved = json.loads(result_path.read_text())
        except (OSError, ValueError):
            saved = {}
        result = saved if isinstance(saved, dict) else {}
        timeout = {"status": "timeout", "limit_seconds": MAX_SECONDS}
        record_result(out, {
            "mode": mode, "model": MODEL, "provider_stubs": False, "verified_stages": [],
            **result, **timeout, "seconds": time.monotonic() - started,
        })
        record(out / "timeout.json", timeout)
    raise SystemExit(code)
