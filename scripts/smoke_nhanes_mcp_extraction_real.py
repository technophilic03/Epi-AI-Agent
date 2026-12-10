#!/usr/bin/env python3.12
"""Drive both real NHANES dataset reviews in the compiled UI once within five minutes."""
from __future__ import annotations

import argparse
from contextlib import suppress
import hashlib
import json
import os
from pathlib import Path
import shutil
import signal
import socket
import stat
import subprocess
import sys
import time
import traceback

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
MODEL = "bedrock:openai.gpt-5.6-terra"


def application():
    """Production FastAPI factory with the isolated child environment."""
    from api.app import build_application
    return build_application(environ=os.environ)


def record(path, obj):
    def serialize(value):
        return value.model_dump(mode="json") if hasattr(value, "model_dump") else str(value)
    path.write_text(json.dumps(obj, indent=2, default=serialize) + "\n")


def reserve_attempt(out, *, require_empty=False):
    out.mkdir(mode=0o700, parents=True, exist_ok=True)
    directory = os.open(out, os.O_DIRECTORY | os.O_NOFOLLOW)
    try:
        info = os.fstat(directory)
        if info.st_uid != os.geteuid():
            raise PermissionError(f"Smoke evidence directory must belong to this user: {out}")
        if stat.S_IMODE(info.st_mode) != 0o700:
            if os.listdir(directory):
                raise FileExistsError(f"Fresh evidence directory required: {out}")
            os.fchmod(directory, 0o700)
            # Recheck after sealing a directory that previously admitted other writers.
            require_empty = True
        if require_empty and os.listdir(directory):
            raise FileExistsError(f"Fresh evidence directory required: {out}")
        marker = os.open("started", os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600, dir_fd=directory)
        with os.fdopen(marker, "w", encoding="utf-8") as stream:
            stream.write(f"{os.getpid()}\n")
    finally:
        os.close(directory)


def verify_worker_reservation(out):
    directory = out.lstat()
    if (not stat.S_ISDIR(directory.st_mode) or directory.st_uid != os.geteuid()
            or stat.S_IMODE(directory.st_mode) != 0o700
            or (out / "started").read_text().strip() != str(os.getppid())):
        raise PermissionError("Launch the smoke through its parent in a private evidence directory")


def checkpoint_store(path, thread, destination):
    from langgraph.checkpoint.sqlite import SqliteSaver
    from api.runtime import graph_config
    from epi_agent.artifacts import StateArtifactStore
    with SqliteSaver.from_conn_string(str(path)) as saver:
        checkpoint = saver.get_tuple(graph_config(thread)).checkpoint
    fields = checkpoint["channel_values"]
    state = fields.get("__root__", fields)
    record(destination, state)
    return StateArtifactStore.from_state(state)


def q1_check(frame, bindings, demographics, diabetes):
    """Independent public-data oracle for the diagnosed-diabetes question only."""
    import pandas as pd
    reference = demographics.merge(diabetes[["SEQN", "DIQ010"]], on="SEQN", how="left", validate="one_to_one")
    reference = reference.set_index("SEQN").sort_index()
    eligible = reference.loc[(reference.RIDAGEYR >= 20) & reference.DIQ010.isin([1, 2, 3])]
    physical = {}
    for alias in frame:
        sources = bindings.get(alias, {}).get("source_fields", [])
        if len(sources) != 1:
            continue
        key = (sources[0]["table"], sources[0]["column"])
        physical[key] = alias
    id_col = physical.get(("DEMO_J", "SEQN")) or physical.get(("DIQ_J", "SEQN"))
    assert id_col and frame[id_col].is_unique and frame[id_col].notna().all(), "Expected one row per CDC participant"
    assert ("DEMO_J", "RIAGENDR") not in physical, "Deselected sex field persisted"
    observed = frame.set_index(id_col).sort_index()
    if observed.index.tolist() == reference.index.tolist():
        domain = "full_interview_sample"
        expected = reference
    else:
        assert observed.index.tolist() == eligible.index.tolist(), "Unexpected CDC participant cohort"
        domain = "eligible_adults"
        expected = eligible
    required = [("DIQ_J", "DIQ010"), ("DEMO_J", "WTINT2YR"), ("DEMO_J", "SDMVSTRA"), ("DEMO_J", "SDMVPSU")]
    if domain == "full_interview_sample" or ("DEMO_J", "RIDAGEYR") in physical:
        required.append(("DEMO_J", "RIDAGEYR"))
    for table, column in required:
        alias = physical.get((table, column))
        assert alias, f"Required Q1 source field missing: {table}.{column}"
        pd.testing.assert_series_equal(observed[alias], expected[column], check_names=False,
                                       check_dtype=False, check_index_type=False)
    status = observed[physical["DIQ_J", "DIQ010"]]
    analysis = observed.loc[status.isin([1, 2, 3])]
    if domain == "full_interview_sample":
        analysis = analysis.loc[analysis[physical["DEMO_J", "RIDAGEYR"]] >= 20]
    assert analysis.index.tolist() == eligible.index.tolist()
    classified = analysis[physical["DIQ_J", "DIQ010"]].eq(1)
    assert classified.tolist() == eligible.DIQ010.eq(1).tolist()
    return {"domain": domain, "eligible_adults": len(eligible), "diagnosed": int(classified.sum()),
            "borderline_in_nondiagnosed": int(eligible.DIQ010.eq(3).sum()),
            "interview_design_fields_checked": ["WTINT2YR", "SDMVSTRA", "SDMVPSU"]}


def verify_files(dataset, plan, excluded_key, raw_dir, *, store):
    import duckdb
    import pandas as pd
    import pyreadstat
    from db_rag.review_contracts import _column_key

    fields = [*plan.content["required_fields"], *(f for c in plan.content["concepts"] for f in c["fields"])]
    assert excluded_key not in {_column_key(f) for f in fields}
    frame = pd.read_parquet(dataset.content["path"])
    assert list(frame) == [f.get("output_column") or f["column"] for f in fields]
    provenance = dataset.content["provenance"]
    details = provenance["nhanes_mcp"]
    assert details["plan_id"] == provenance["plan_id"] == plan.id
    assert details["plan_version"] == provenance["plan_version"] == plan.version
    assert details["sources"] and all(c["tool"] == "export_source" for c in details["calls"])
    python = provenance.get("language") == "python"
    raw_tables = {}
    for src in details["sources"]:
        table = src["table"]
        path, = [p for p in raw_dir.iterdir() if p.name.casefold() == (table + ".xpt").casefold()]
        assert hashlib.sha256(path.read_bytes()).hexdigest() == src["xpt_sha256"]
        raw, metadata = pyreadstat.read_xport(path)
        if python:
            for name, storage_type in metadata.readstat_variable_types.items():
                if storage_type == "string":
                    raw[name] = raw[name].astype("string").replace(r"^ *\Z", pd.NA, regex=True)
        numeric = raw.select_dtypes("number").columns
        raw[numeric] = raw[numeric].mask(raw[numeric].abs() < 1e-30, 0.0)
        raw_tables[table] = raw

    kind, id_field, version_field = (("extraction_code", "extraction_code_id", "extraction_code_version")
                                     if python else ("validated_sql", "sql_id", "sql_version"))
    record = store.require(provenance[id_field])
    assert record.kind == kind and record.status == "approved" and record.version == provenance[version_field]
    assert record.content["plan_id"] == plan.id and record.content["plan_version"] == plan.version
    assert record.content["nhanes_mcp"] == details
    if python:
        from epi_agent.artifacts import DatasetPlan
        from epi_agent.nhanes_mcp.transform import compile_plan

        assert "sql_id" not in provenance and "sql" not in provenance
        assert record.content["language"] == "python" and record.content["execution"] == details["execution"]
        code = record.content["code"]
        code_hash = hashlib.sha256(code.encode("utf-8")).hexdigest()
        assert code and code_hash == record.content["code_sha256"] == provenance["code_sha256"] == details["execution"]["code_sha256"]
        # This reference query independently interprets the frozen single-cycle plan.
        contract = DatasetPlan.model_validate(plan.content)
        books = {table: store.require(pin).content for table, pin in contract.source_codebooks.items()}
        reference_sql, needed, _ = compile_plan(contract, contract.required_fields[0].source, books)
        assert needed.keys() == raw_tables.keys()
    else:
        assert provenance.get("language") in {None, "sql"} and "extraction_code_id" not in provenance
        reference_sql = record.content["sql"]
        assert reference_sql == details["transformation"] == provenance["sql"]
        code_hash = hashlib.sha256(reference_sql.encode("utf-8")).hexdigest()
        assert code_hash == record.content["sql_sha256"]

    with duckdb.connect() as db:
        for table, raw in raw_tables.items():
            db.register(table, raw)
        expected = db.execute(reference_sql).fetchdf(date_as_object=python)
    key = fields[0].get("output_column") or fields[0]["column"]

    def ordered_values(data):
        ordered = data.sort_values(key).reset_index(drop=True)
        # DuckDB and pandas use different sentinels for the same missing value.
        return ordered.astype(object).where(ordered.notna(), None)

    pd.testing.assert_frame_equal(ordered_values(frame), ordered_values(expected), check_exact=True)

    assert len(frame)
    scientific = q1_check(frame, provenance["output_column_sources"], raw_tables["DEMO_J"], raw_tables["DIQ_J"])
    return {"rows": len(frame), "columns": list(frame), "sources": details["sources"],
            "code_sha256": code_hash, "excluded_key": excluded_key, "independent_scientific_check": scientific}


def isolated_environment(args, out):
    from utils.env_loader import load_app_environment

    load_app_environment(args.environment_root)
    environment = dict(os.environ)
    for variable in ("OPENAI_API_KEY", "ANTHROPIC_API_KEY"):
        environment[variable] = ""
    cache = out / "cache"
    study = out / "study"
    shutil.copytree(args.cache, cache)
    shutil.copytree(args.study_root, study)
    runtime = out / "runtime"
    environment.update(REPORT_AGENT_RUNTIME_ROOT=str(runtime), REPORT_AGENT_CHECKPOINT_DB_PATH=str(runtime / "checkpoints.db"),
        REPORT_AGENT_STATIC_DIR=str(ROOT / "frontend/dist"), REPORT_AGENT_AUTH_MODE="local",
        REPORT_AGENT_EXECUTION_BACKEND="local", REPORT_AGENT_AI_BUDGET_ENABLED="false", REPORT_AGENT_STUDY_ROOT=str(study),
        REPORT_AGENT_CUSTOM_MODELS_PATH=str(args.model_profile.resolve()), EPI_NHANES_MCP_CYCLES="2017-2018",
        EPI_NHANES_MCP_ONLY="0", NHANES_MCP_CACHE=str(cache), NHANES_MCP_DATA_DIR=str(args.raw_dir.resolve()),
        DB_RAG_EMBEDDING_PROFILE="bedrock-cohere-embed-v4", DB_RAG_EMBEDDING_MODEL="Bedrock/cohere-embed-v4-1536",
        PYTHONPATH=str(ROOT), PYTHONDONTWRITEBYTECODE="1")
    return environment


def worker(args):
    import requests
    from playwright.sync_api import sync_playwright
    from epi_agent.datasets import resolve_dataset
    from epi_agent.protocol import ToolContext, ToolExecutionError
    from epi_agent.studies import StudyRegistry
    from scripts.e2e_agent_activity_timeline_real import _launch_browser
    started = time.monotonic()
    out = args.output.resolve()
    environment = isolated_environment(args, out)
    runtime = Path(environment["REPORT_AGENT_RUNTIME_ROOT"])
    checkpoint = Path(environment["REPORT_AGENT_CHECKPOINT_DB_PATH"])
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        port = sock.getsockname()[1]
    url = f"http://127.0.0.1:{port}"
    def api(path):
        response = requests.get(url + path, timeout=3)
        response.raise_for_status()
        return response.json()
    scenario, = [entry for entry in json.loads(args.questions.read_text()) if entry["id"] == "E2E_NHN_001"]
    question = scenario["query"]
    assert hashlib.sha256(question.encode()).hexdigest() == "1c21ecb775e4e3b998b45e3e5a1cfd9356fd574a01f347a726b7c64f6f1e33ac"
    query = ("Use NHANES 2017–2018. Prepare the dataset for this question and leave the estimates for a later turn. " +
             question + " Include sex as a separate optional descriptive variable for me to consider at plan review.")
    record(out / "request.json", {"question": query, "model": MODEL})
    result = {"status": "running", "model": MODEL}
    record(out / "result.json", result)
    page = thread = browser = None
    def state():
        data = api(f"/api/threads/{thread}/state")
        record(out / "latest-state.json", data)
        return data
    def wait_until(predicate):
        while time.monotonic() - started < 275:
            value = predicate()
            if value:
                return value
            time.sleep(.3)
        raise TimeoutError("Timed out waiting for the real app")
    def wait_review(kind):
        def current():
            data = state()
            if (data.get("active_interrupt") or {}).get("type") == kind:
                return data
            if (data.get("run") or {}).get("state") == "error":
                raise RuntimeError("Agent run failed; see latest-state.json")
            return None
        return wait_until(current)
    with (out / "api.log").open("w") as log:
        process = subprocess.Popen([sys.executable, "-m", "uvicorn", "scripts.smoke_nhanes_mcp_extraction_real:application",
            "--factory", "--host", "127.0.0.1", "--port", str(port)], cwd=ROOT, env=environment, stdout=log, stderr=subprocess.STDOUT)
        try:
            def healthy():
                if process.poll() is not None:
                    raise RuntimeError("Backend exited; see api.log")
                try:
                    return requests.get(url + "/api/health", timeout=1).ok
                except requests.RequestException:
                    return False
            wait_until(healthy)
            with sync_playwright() as playwright:
                try:
                    browser = _launch_browser(playwright)
                    page = browser.new_page()
                    page.set_default_timeout(10000)
                    page.goto(url)
                    options = api("/api/runtime/options")
                    record(out / "runtime-options.json", options)
                    assert options["embedding_startup_status"]["available"], options["embedding_startup_status"]
                    page.get_by_label("Model", exact=True).select_option(MODEL)
                    page.get_by_label("Ask a question about your dataset!").fill(query)
                    page.get_by_role("button", name="Send", exact=True).click()
                    thread = wait_until(lambda: next((v["thread_id"] for v in api("/api/conversations")["items"]), None))
                    result["thread_id"] = thread
                    initial = wait_review("dataset_plan_review")
                    assert initial["model_name"] == MODEL
                    record(out / "plan-review.json", initial)
                    assert not initial["datasets"]
                    groups = initial["active_interrupt"]["view"]["concept_groups"]
                    optional, = [c for g in groups for c in g["columns"]
                                 if (c["source"], c["table"], c["column"]) == ("blackswan-2017-2018", "DEMO_J", "RIAGENDR")]
                    page.get_by_role("button", name="All concepts", exact=True).click()
                    checkbox = page.get_by_role("checkbox", name=f"{optional['table']} · {optional['column']}", exact=True)
                    assert checkbox.is_checked(), "Sex was not originally selected"
                    checkbox.uncheck()
                    assert not checkbox.is_checked()
                    page.screenshot(path=str(out / "deselected.png"))
                    page.get_by_role("button", name="Approve plan and extract", exact=True).click()
                    dataset_state = wait_review("dataset_review")
                    record(out / "dataset-review.json", dataset_state)
                    page.get_by_role("button", name="Approve", exact=True).wait_for()
                    page.screenshot(path=str(out / "dataset-review.png"))
                    store = checkpoint_store(checkpoint, thread, out / "pending-checkpoint.json")
                    dataset, = store.list_artifacts(kind="subset")
                    approved, = [p for p in store.list_artifacts(kind="dataset_plan") if p.status == "approved"]
                    assert dataset.status == "pending_review"
                    result.update(verify_files(dataset, approved, optional["key"], args.raw_dir, store=store))
                    dataset_args = dict(dataset_id=dataset.id, dataset_version=dataset.version, dataset_kind=dataset.kind)
                    def resolve(store):
                        context = ToolContext(studies=StudyRegistry(), artifact_store=store, thread_id=thread, policy=None)
                        return resolve_dataset(dataset_args, context, runtime_root=runtime)
                    try:
                        resolve(store)
                    except ToolExecutionError as exc:
                        assert exc.code == "DATASET_NOT_SELECTABLE"
                    else:
                        raise AssertionError("Pending dataset was selectable")
                    page.get_by_role("button", name="Approve", exact=True).click()
                    def approved_store():
                        current = checkpoint_store(checkpoint, thread, out / "latest-checkpoint.json")
                        return current if current.require(dataset.id).status == "active" else None
                    final_store = wait_until(approved_store)
                    active, frame = resolve(final_store)
                    assert len(frame) == result["rows"]
                    result.update(status="passed", selectable_dataset=active.id, quality_report=next(iter(store.list_artifacts(kind="dataset_quality_report"))).id)
                    record(out / "approved-api-state.json", state())
                finally:
                    if page:
                        with suppress(Exception):
                            (out / "page.txt").write_text(page.locator("body").inner_text(timeout=2000))
                            (out / "page.html").write_text(page.content())
                            page.screenshot(path=str(out / "page.png"), timeout=2000)
                    if browser:
                        browser.close()
        except BaseException:
            result.update(status="failed", traceback=traceback.format_exc())
            if thread:
                with suppress(Exception):
                    state()
                with suppress(Exception):
                    checkpoint_store(checkpoint, thread, out / "failure-checkpoint.json")
            raise
        finally:
            process.terminate()
            with suppress(subprocess.TimeoutExpired):
                process.wait(timeout=2)
            if process.poll() is None:
                process.kill()
            result["seconds"] = time.monotonic() - started
            record(out / "result.json", result)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("output", "environment-root", "study-root", "model-profile", "questions", "cache", "raw-dir"):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--worker", action="store_true", help=argparse.SUPPRESS)
    args = parser.parse_args()
    if args.worker:
        verify_worker_reservation(args.output)
        worker(args)
        return
    reserve_attempt(args.output, require_empty=True)
    with (args.output / "driver.log").open("w") as log:
        child = subprocess.Popen([sys.executable, __file__, *sys.argv[1:], "--worker"], start_new_session=True, stdout=log, stderr=subprocess.STDOUT)
        try:
            code = child.wait(timeout=296)
        except subprocess.TimeoutExpired:
            os.killpg(child.pid, signal.SIGKILL)
            record(args.output / "timeout.json", {"status": "timeout", "limit_seconds": 296})
            raise
    if code:
        raise SystemExit(code)


if __name__ == "__main__":
    main()
