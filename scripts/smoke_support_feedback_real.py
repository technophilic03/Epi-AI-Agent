#!/usr/bin/env python3.12
"""Once-only support feedback acceptance through real FastAPI and compiled UI."""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import signal
import sqlite3
import subprocess
import sys
import time
import traceback

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--artifact-dir", type=Path, required=True)
    args = parser.parse_args()
    if not __debug__:
        parser.error("Assertions must be enabled")
    os.umask(0o077)
    artifacts = args.artifact_dir.resolve()
    artifacts.mkdir(parents=True, exist_ok=True)
    with (artifacts / "started.json").open("x") as stream:
        json.dump({"started_at": time.time(), "maximum_seconds": 295, "run_once": True}, stream)

    import requests
    from playwright.sync_api import expect, sync_playwright
    from scripts.e2e_process_harness import _find_available_port, _start_process, _terminate_process, _wait_for_http
    from scripts.verify_working_demo_delivery import collect_delivery_violations
    from utils.env_loader import load_app_environment

    started = time.monotonic()
    process = page = None
    receipt = {"result": "FAIL", "provider_stubs": False, "auth_mode": "local", "page_errors": []}

    def expired(*_):
        raise TimeoutError("Feedback smoke reached its 295-second deadline")

    signal.signal(signal.SIGALRM, expired)
    signal.alarm(295)
    try:
        assert not collect_delivery_violations(ROOT), "Rebuild and verify the frontend manifest first"
        load_app_environment(ROOT)
        environment = dict(os.environ)
        studies = artifacts / "studies"
        studies.mkdir()
        runtime = artifacts / "runtime"
        environment.update(REPORT_AGENT_AUTH_MODE="local", REPORT_AGENT_EXECUTION_BACKEND="local",
            REPORT_AGENT_STUDY_ROOT=str(studies), REPORT_AGENT_RUNTIME_ROOT=str(runtime),
            REPORT_AGENT_CHECKPOINT_DB_PATH=str(runtime / "checkpoints.sqlite3"),
            REPORT_AGENT_STATIC_DIR=str(ROOT / "frontend/dist"))
        environment.pop("REPORT_AGENT_PYTHON_WORKER_LAUNCHER", None)
        port = _find_available_port("127.0.0.1", 8985)
        origin = f"http://127.0.0.1:{port}"
        process = _start_process(name="Feedback FastAPI", args=[sys.executable, "-m", "uvicorn",
            "api.app:build_application", "--factory", "--host", "127.0.0.1", "--port", str(port)],
            cwd=ROOT, env=environment, log_path=artifacts / "backend.log", start_new_session=False)
        _wait_for_http(origin + "/api/health", deadline=min(started + 120, time.monotonic() + 100),
            name="Feedback FastAPI", expected_status=200, processes=[process])
        with sync_playwright() as playwright:
            browser = playwright.chromium.launch(channel="chrome", headless=True, timeout=15000)
            try:
                page = browser.new_page(viewport={"width": 1280, "height": 900})
                page.set_default_timeout(15000)
                page.on("pageerror", lambda error: receipt["page_errors"].append(str(error)))
                page.goto(origin)
                trigger = page.get_by_role("button", name="Feedback", exact=True)
                expect(trigger).to_be_visible()
                page.screenshot(path=str(artifacts / "desktop-button.png"))
                trigger.click()
                dialog = page.get_by_role("dialog", name="Send feedback")
                expect(dialog).to_be_visible()
                assert dialog.get_by_role("textbox").count() == 2
                assert dialog.get_by_label("Email", exact=True).count() == 0
                expect(dialog.get_by_role("button", name="Send feedback")).to_be_disabled()
                dialog.get_by_label("Name", exact=True).fill("Feedback acceptance researcher")
                dialog.get_by_label("Feedback", exact=True).fill("The dataset upload failed with an error. This is a local acceptance message.")
                page.screenshot(path=str(artifacts / "desktop-popup.png"))
                page.keyboard.press("Escape")
                expect(dialog).not_to_be_visible()
                expect(trigger).to_be_focused()
                trigger.click()
                expect(dialog.get_by_label("Feedback", exact=True)).to_have_value("The dataset upload failed with an error. This is a local acceptance message.")
                with page.expect_response(lambda response: response.url.endswith("/api/feedback") and response.request.method == "POST") as response_info:
                    dialog.get_by_role("button", name="Send feedback", exact=True).click()
                response = response_info.value
                receipt["submission"] = {"status": response.status, "body": response.json()}
                assert response.status == 201
                expect(dialog.get_by_role("status")).to_contain_text("Thank you")
                expect(dialog.get_by_label("Feedback", exact=True)).to_have_value("")
                body = response.request.post_data_json
                replay = requests.post(origin + "/api/feedback", json=body, timeout=10)
                assert replay.status_code == 201 and replay.json() == response.json()
                with sqlite3.connect(runtime / "feedback.sqlite3") as connection:
                    connection.row_factory = sqlite3.Row
                    rows = [dict(row) for row in connection.execute("SELECT * FROM support_feedback")]
                assert len(rows) == 1 and rows[0]["owner_user_id"] == "local-user"
                assert rows[0]["name"] == body["name"] and rows[0]["message"] == body["message"]
                assert rows[0]["email"] is None
                receipt["persisted"] = rows
                exported = subprocess.check_output([sys.executable, str(ROOT / "scripts/export_feedback.py"),
                    "--db", str(runtime / "feedback.sqlite3")], cwd=ROOT, text=True, timeout=10)
                assert json.loads(exported) == rows[0]
                (artifacts / "export.jsonl").write_text(exported)
                page.screenshot(path=str(artifacts / "success.png"))
                dialog.get_by_role("button", name="Close feedback").click()
                page.set_viewport_size({"width": 390, "height": 844})
                trigger.click()
                expect(dialog).to_be_visible()
                box = dialog.bounding_box()
                assert box and box["x"] >= 0 and box["x"] + box["width"] <= 391
                page.screenshot(path=str(artifacts / "mobile-popup.png"))
                dialog.get_by_role("button", name="Close feedback").click()
                page.evaluate("window.scrollTo(0, document.body.scrollHeight)")
                trigger_box = trigger.bounding_box()
                send_box = page.get_by_role("button", name="Send", exact=True).bounding_box()
                assert trigger_box and send_box
                assert send_box["y"] + send_box["height"] <= trigger_box["y"], (send_box, trigger_box)
                page.screenshot(path=str(artifacts / "mobile-button.png"))
                assert not receipt["page_errors"]
                receipt["result"] = "PASS"
            except BaseException:
                if page:
                    try:
                        page.screenshot(path=str(artifacts / "failure.png"), timeout=2000)
                        (artifacts / "page.txt").write_text(page.locator("body").inner_text(timeout=2000))
                    except Exception:
                        pass
                raise
            finally:
                browser.close()
    except BaseException:
        (artifacts / "traceback.txt").write_text(traceback.format_exc())
    finally:
        signal.alarm(0)
        _terminate_process(process, deadline=time.monotonic() + 3)
        receipt["elapsed_seconds"] = round(time.monotonic() - started, 2)
        (artifacts / "result.json").write_text(json.dumps(receipt, indent=2) + "\n")
    print(json.dumps({"result": receipt["result"], "elapsed_seconds": receipt["elapsed_seconds"], "artifacts": str(artifacts)}))
    return 0 if receipt["result"] == "PASS" else 1


if __name__ == "__main__":
    raise SystemExit(main())
