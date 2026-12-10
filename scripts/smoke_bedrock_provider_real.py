#!/usr/bin/env python3
"""Run exactly one production-browser Bedrock verification (two model families).

Build frontend/dist and verify its manifest before invoking this script. No
browser downloads, Vite server, provider probes, or complete-flow retries occur.
An outer process enforces the global deadline, including failure diagnostics and
cleanup. Reusing an artifact directory is rejected to preserve the first run.
"""
from __future__ import annotations

import argparse
import json
import math
import os
from pathlib import Path
import signal
import shutil
import socket
import subprocess
import sys
import tempfile
import threading
import time
import traceback
from typing import Any, Mapping
import uuid

import requests

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

MODELS = ("bedrock:amazon.nova-micro-v1:0", "bedrock:amazon.nova-lite-v1:0")
MESSAGE_LABEL = "Ask a question about your dataset!"


def server_command(port: int, *, verify_runtime_settings: bool = False) -> list[str]:
    factory = "scripts.smoke_bedrock_runtime_settings_real:build_application" if verify_runtime_settings else "api.app:build_application"
    return [sys.executable, "-m", "uvicorn", factory, "--factory", "--host", "127.0.0.1", "--port", str(port)]


def child_environment(environ: Mapping[str, str], artifacts: Path) -> dict[str, str]:
    env = dict(environ)
    for name in ("OPENAI_API_KEY", "ANTHROPIC_API_KEY", "OPENROUTER_API_KEY"):
        # Presence protects these empty values against normal dotenv loading.
        env[name] = ""
    env["REPORT_AGENT_ENABLED_CUSTOM_ENDPOINTS"] = ""
    env["REPORT_AGENT_RUNTIME_ROOT"] = str(artifacts / "runtime")
    env["REPORT_AGENT_CHECKPOINT_DB_PATH"] = str(artifacts / "runtime/agent_memory_fastapi.db")
    env["REPORT_AGENT_STATIC_DIR"] = str(REPO_ROOT / "frontend/dist")
    env.setdefault("REPORT_AGENT_STUDY_ROOT", str(REPO_ROOT / "study_data"))
    env["PYTHONPATH"] = str(REPO_ROOT)
    env["PYTHONUNBUFFERED"] = "1"
    return env


def create_artifact_directory(target: Path | None) -> Path:
    if target is None:
        return Path(tempfile.mkdtemp(prefix="bedrock-provider-real-"))
    target = target.resolve()
    target.mkdir(parents=True, exist_ok=False)
    return target


def assert_completed_state(state: dict, model: str, marker: str, *, expected_target: str | None = None) -> None:
    run = state.get("run") or {}
    assert run.get("state") == "done", "Conversation did not finish successfully"
    assert not run.get("error") and not run.get("error_code"), "Run reported an error"
    assert not state.get("active_interrupt"), "Unexpected workflow interruption"
    assert state.get("model_name") == model, "Selected model identity changed"
    usage = state.get("agent_usage") or {}
    assert usage.get("provider") == "bedrock", "Response was not billed through Bedrock"
    assert str(usage.get("served_model_id") or "").strip(), "Missing served inference target"
    selected_target = model.removeprefix("bedrock:")
    served_target = usage["served_model_id"]
    allowed_targets = {selected_target}
    from utils.bedrock import _capabilities
    if _capabilities(selected_target) is not None:
        allowed_targets.update(f"{scope}.{selected_target}" for scope in ("us", "eu", "apac", "jp", "au", "in", "us-gov", "sa", "amer"))
    if expected_target is not None:
        allowed_targets = {expected_target}
    assert served_target in allowed_targets, "Served inference target does not match the selected model"
    assert (usage.get("input_tokens") or 0) > 0, "Missing input usage"
    assert (usage.get("output_tokens") or 0) > 0, "Missing output usage"
    assert any(message.get("role") == "assistant" and marker in str(message.get("text") or "") for message in state.get("conversation", [])), "Assistant did not return the unique marker"


def assert_catalog(options: dict, models: list[str], excluded_providers: list[str], *,
                   expected_default: str | None = MODELS[0], exact_catalog: bool = False) -> None:
    from utils.bedrock import bedrock_model_vendor
    from types import SimpleNamespace

    if expected_default is not None:
        assert options.get("defaults", {}).get("model_name") == expected_default, "Unexpected Bedrock default model"
    choices = {option["id"]: option for option in options.get("models", [])}
    assert len(choices) == len(options.get("models", [])), "Duplicate model choices"
    for model in models:
        assert model in choices and choices[model].get("provider") == "bedrock", f"Required Bedrock model unavailable: {model}"
    assert all(option.get("provider") == "bedrock" for option in choices.values()), "Unexpected non-Bedrock choices in isolated smoke"
    if exact_catalog:
        assert set(choices) == set(models), "Unexpected models in exact Bedrock catalog"
    for model_id in choices:
        # Public canonical identities contain the exact AWS base or target;
        # metadata-based filtering of custom identities has offline contracts.
        identity = SimpleNamespace(bedrock_base_model_id=None, served_model_id=model_id.removeprefix("bedrock:"))
        assert bedrock_model_vendor(identity) not in excluded_providers, f"Excluded Bedrock vendor in catalog: {model_id}"


def assert_rendered_catalog(choices: list[dict], selected_default: str, models: list[str],
                            excluded_providers: list[str], *,
                            expected_labels: Mapping[str, str] | None = None, **checks) -> None:
    """Check option text and selected value read from the actual browser picker."""
    assert_catalog({"defaults": {"model_name": selected_default}, "models": [
        {**choice, "provider": choice.get("provider", "bedrock")} for choice in choices
    ]}, models, excluded_providers, **checks)
    if expected_labels is not None:
        assert {choice["id"]: choice["label"] for choice in choices} == expected_labels, "Rendered model labels differ from the API"


class Evidence:
    def __init__(self, directory: Path, environ: Mapping[str, str]):
        self.directory = directory
        self.secrets = sorted({value for name, value in environ.items() if value and any(part in name.upper() for part in ("API_KEY", "TOKEN", "PASSWORD", "SECRET", "ACCESS_KEY"))}, key=len, reverse=True)
        self.state: dict[str, Any] = {}
        self.thread_id = ""
        self.stage = "startup"

    def redact(self, text: str) -> str:
        for secret in self.secrets:
            text = text.replace(secret, "[REDACTED]")
        return text

    def text(self, name: str, value: str) -> None:
        (self.directory / name).write_text(self.redact(value), encoding="utf-8")

    def json(self, name: str, value: Any) -> None:
        self.text(name, json.dumps(value, indent=2, ensure_ascii=False, default=str) + "\n")

    def page(self, prefix: str, page: Any | None) -> None:
        if page is None:
            if (self.directory / "browser-status.json").exists():
                saved_pages = sorted(self.directory.glob("*-page.txt"), key=lambda path: path.stat().st_mtime, reverse=True)
                saved_images = sorted(self.directory.glob("*-screenshot.png"), key=lambda path: path.stat().st_mtime, reverse=True)
                text = saved_pages[0].read_text() if saved_pages else "Browser opened; page unavailable after worker termination.\n"
                self.text(f"{prefix}-page.txt", text)
                if saved_images:
                    shutil.copyfile(saved_images[0], self.directory / f"{prefix}-screenshot.png")
                else:
                    self.text(f"{prefix}-screenshot-unavailable.txt", "Browser opened; screenshot unavailable after worker termination.\n")
            else:
                self.text(f"{prefix}-page.txt", "Browser never opened; page text is unavailable.\n")
                self.text(f"{prefix}-screenshot-unavailable.txt", "Browser never opened; no screenshot is available.\n")
            return
        try:
            self.text(f"{prefix}-page.txt", page.locator("body").inner_text(timeout=700))
        except Exception as error:
            self.text(f"{prefix}-page.txt", f"Page text unavailable: {error}\n")
        try:
            page.screenshot(path=str(self.directory / f"{prefix}-screenshot.png"), full_page=True, timeout=1000)
        except Exception as error:
            self.text(f"{prefix}-screenshot-unavailable.txt", f"Screenshot unavailable: {error}\n")

    def failure(self, error: BaseException, page: Any | None) -> None:
        if not self.state:
            saved_states = sorted(self.directory.glob("conversation-*-state.json"), key=lambda path: path.stat().st_mtime, reverse=True)
            if saved_states:
                self.state = json.loads(saved_states[0].read_text())
        self.text("failure.txt", "".join(traceback.format_exception(type(error), error, error.__traceback__)))
        self.json("failure-state.json", {"stage": self.stage, "thread_id": self.thread_id, "last_raw_state": self.state})
        self.page("failure", page)
        self.json("result.json", {"status": "failed", "stage": self.stage, "error_type": type(error).__name__, "retry_performed": False})


def remaining(deadline: float, cap: float = 10) -> float:
    value = deadline - time.monotonic()
    if value <= 0:
        raise TimeoutError("Global Bedrock browser smoke deadline exhausted")
    return min(value, cap)


def timeout_ms(deadline: float, cap: float = 25) -> int:
    return max(1, int(remaining(deadline, cap) * 1000))


def get_json(url: str, deadline: float) -> dict:
    response = requests.get(url, timeout=remaining(deadline, 5))
    response.raise_for_status()
    return response.json()


def available_port() -> int:
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        return int(sock.getsockname()[1])


def copy_backend_log(process: subprocess.Popen, evidence: Evidence) -> None:
    assert process.stdout is not None
    with (evidence.directory / "backend.log").open("w", encoding="utf-8") as handle:
        for line in process.stdout:
            handle.write(evidence.redact(line))
            handle.flush()


def browser_flow(args, evidence: Evidence, base_url: str, deadline: float) -> None:
    from playwright.sync_api import sync_playwright

    page = None
    browser = None
    with sync_playwright() as playwright:
        try:
            evidence.stage = "browser_launch"
            browser = playwright.chromium.launch(channel=args.browser_channel, headless=not args.headful, timeout=timeout_ms(deadline))
            page = browser.new_page(viewport={"width": 1440, "height": 1000})
            evidence.json("browser-status.json", {"opened": True})
            page.goto(base_url, wait_until="domcontentloaded", timeout=timeout_ms(deadline))
            evidence.page("browser-opened", page)
            options = get_json(f"{base_url}/api/runtime/options", deadline)
            expected_labels = {model["id"]: model["label"] for model in options["models"]}
            thread_ids = []
            for index, model in enumerate(args.models):
                evidence.stage = f"conversation_{index + 1}"
                marker = f"BEDROCK_{index + 1}_{uuid.uuid4().hex[:12]}"
                if index:
                    page.get_by_role("button", name="New conversation", exact=True).click(timeout=timeout_ms(deadline))
                picker = page.get_by_label("Model", exact=True)
                picker.wait_for(timeout=timeout_ms(deadline))
                rendered = picker.locator('option').evaluate_all("options => options.map(option => ({id: option.value, label: option.textContent, provider: option.parentElement.label === 'Amazon Bedrock' ? 'bedrock' : 'other'}))")
                selected = picker.input_value()
                evidence.json(f"conversation-{index + 1}-rendered-catalog.json", {"selected": selected, "models": rendered})
                assert_rendered_catalog(rendered, selected, args.models, args.excluded_providers,
                    expected_default=args.expected_default if index == 0 else None,
                    exact_catalog=args.exact_catalog, expected_labels=expected_labels)
                grouped_option = picker.locator(f'optgroup[label="Amazon Bedrock"] option[value="{model}"]')
                grouped_option.wait_for(state="attached", timeout=timeout_ms(deadline))
                assert grouped_option.count() == 1, f"Bedrock option missing from Amazon Bedrock group: {model}"
                picker.select_option(model, timeout=timeout_ms(deadline))
                assert picker.input_value() == model
                page.get_by_label(MESSAGE_LABEL, exact=True).fill(f"Reply with exactly {marker}. This is a simple greeting check; no data analysis is requested.", timeout=timeout_ms(deadline))
                with page.expect_response(lambda response: response.url.endswith("/api/threads") and response.request.method == "POST", timeout=timeout_ms(deadline)) as created:
                    page.get_by_role("button", name="Send", exact=True).click(timeout=timeout_ms(deadline))
                response = created.value
                evidence.json(f"conversation-{index + 1}-thread-response.json", {"status": response.status, "body": response.json()})
                assert response.ok, "Thread creation failed"
                evidence.thread_id = str(response.json()["thread_id"])
                assert evidence.thread_id not in thread_ids, "New conversation reused the previous thread"
                thread_ids.append(evidence.thread_id)
                while True:
                    evidence.state = get_json(f"{base_url}/api/threads/{evidence.thread_id}/state", deadline)
                    evidence.json(f"conversation-{index + 1}-state.json", evidence.state)
                    run_state = (evidence.state.get("run") or {}).get("state")
                    if run_state in {"done", "error", "timeout", "cancelled", "interrupted"}:
                        break
                    time.sleep(remaining(deadline, 0.3))
                assert_completed_state(evidence.state, model, marker, expected_target=args.expected_targets.get(model))
                # A user bubble also contains the marker; require the assistant bubble.
                page.locator(".message-assistant").filter(has_text=marker).wait_for(timeout=timeout_ms(deadline))
                evidence.page(f"conversation-{index + 1}", page)
                evidence.json(f"conversation-{index + 1}-verification.json", {"model_name": model, "marker": marker, "thread_id": evidence.thread_id, "agent_usage": evidence.state["agent_usage"], "rendered_assistant_marker": True})
            if args.verify_runtime_settings:
                from scripts.smoke_bedrock_runtime_settings_real import assert_factory_evidence
                assert_factory_evidence(evidence.directory, args.models)
            evidence.json("result.json", {"status": "passed", "models": list(args.models), "thread_ids": thread_ids, "retry_performed": False})
        except BaseException as error:
            evidence.failure(error, page)
            raise
        finally:
            if browser is not None:
                browser.close()


def worker(args) -> int:
    from utils.env_loader import load_app_environment
    from scripts.verify_working_demo_delivery import collect_delivery_violations

    load_app_environment(REPO_ROOT)
    evidence = Evidence(args.artifact_dir, os.environ)
    evidence.json("runtime-options.json", {"not_fetched": True})
    evidence.text("backend.log", "Backend has not started.\n")
    process = None
    logger = None
    # Leave time for evidence and cleanup before the supervisor's hard deadline.
    deadline = min(args.deadline, time.monotonic() + args.timeout_seconds) - min(5, args.timeout_seconds / 5)
    def expired(_signum, _frame):
        raise TimeoutError("Global smoke deadline reached; reserving cleanup time")
    signal.signal(signal.SIGALRM, expired)
    signal.setitimer(signal.ITIMER_REAL, max(0.001, deadline - time.monotonic()))
    try:
        problems = collect_delivery_violations(REPO_ROOT)
        assert not problems, "; ".join(problems)
        env = child_environment(os.environ, args.artifact_dir)
        Path(env["REPORT_AGENT_RUNTIME_ROOT"]).mkdir(parents=True)
        evidence.json("invocation.json", {"models": list(args.models), "excluded_providers": args.excluded_providers,
            "expected_default": args.expected_default, "exact_catalog": args.exact_catalog,
            "expected_targets": args.expected_targets,
            "browser_channel": args.browser_channel, "global_timeout_seconds": args.timeout_seconds, "runtime_root": env["REPORT_AGENT_RUNTIME_ROOT"], "study_root": env["REPORT_AGENT_STUDY_ROOT"], "static_dir": env["REPORT_AGENT_STATIC_DIR"], "region": env.get("BEDROCK_REGION") or env.get("AWS_REGION") or env.get("AWS_DEFAULT_REGION"), "direct_provider_keys_disabled": True, "retry_performed": False})
        port = available_port()
        base_url = f"http://127.0.0.1:{port}"
        process = subprocess.Popen(server_command(port, verify_runtime_settings=args.verify_runtime_settings), cwd=REPO_ROOT, env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
        logger = threading.Thread(target=copy_backend_log, args=(process, evidence), daemon=True)
        logger.start()
        evidence.stage = "backend_readiness"
        while True:
            if process.poll() is not None:
                raise RuntimeError(f"Production FastAPI exited with status {process.returncode}; inspect backend.log")
            try:
                options = get_json(f"{base_url}/api/runtime/options", deadline)
                evidence.json("runtime-options.json", options)
                break
            except requests.RequestException:
                time.sleep(remaining(deadline, 0.3))
        assert_catalog(options, args.models, args.excluded_providers,
            expected_default=args.expected_default, exact_catalog=args.exact_catalog)
        if args.verify_runtime_settings:
            from scripts.smoke_bedrock_runtime_settings_real import assert_runtime_options
            expected = json.loads((args.artifact_dir / "expected-runtime-settings.json").read_text())
            assert_runtime_options(options, expected)
        ui = requests.get(base_url, timeout=remaining(deadline, 5))
        ui.raise_for_status()
        assert 'type="module"' in ui.text, "Backend did not serve the compiled frontend"
        browser_flow(args, evidence, base_url, deadline)
        return 0
    except BaseException as error:
        if not (args.artifact_dir / "failure.txt").exists():
            evidence.failure(error, page=None)
        return 1
    finally:
        signal.setitimer(signal.ITIMER_REAL, 0)
        if process is not None and process.poll() is None:
            process.terminate()
            try:
                process.wait(timeout=0.6)
            except subprocess.TimeoutExpired:
                process.kill()
        if logger is not None:
            logger.join(timeout=0.3)


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--models", nargs="+", default=list(MODELS), help="Exact Bedrock local model IDs to select through the UI")
    parser.add_argument("--excluded-providers", nargs="*", default=[], help="Bedrock vendors that must be absent from the catalog")
    parser.add_argument("--expected-default", default=MODELS[0], help="Expected real API and initial rendered model selection")
    parser.add_argument("--exact-catalog", action="store_true", help="Require the catalog to contain exactly --models")
    parser.add_argument("--expected-targets", nargs="*", default=[], metavar="MODEL=AWS_TARGET", help="Require exact AWS usage targets")
    parser.add_argument("--artifact-dir", type=Path, help="New directory only; existing paths are rejected")
    parser.add_argument("--timeout-seconds", type=float, default=300)
    parser.add_argument("--browser-channel", default="chrome", help="Installed browser channel; no downloads")
    parser.add_argument("--headful", action="store_true")
    parser.add_argument("--verify-runtime-settings", action="store_true", help="Observe actual production factory profiles and transport settings")
    parser.add_argument("--worker", action="store_true", help=argparse.SUPPRESS)
    parser.add_argument("--deadline", type=float, default=0, help=argparse.SUPPRESS)
    args = parser.parse_args(argv)
    if not math.isfinite(args.timeout_seconds) or not 0 < args.timeout_seconds <= 300:
        parser.error("--timeout-seconds must be finite, greater than 0 and at most 300")
    if any(not model.startswith("bedrock:") for model in args.models):
        parser.error("--models requires bedrock: local model IDs")
    targets = {}
    for pair in args.expected_targets:
        model, separator, target = pair.partition("=")
        if not separator or not model.startswith("bedrock:") or not target:
            parser.error("--expected-targets requires bedrock:MODEL=AWS_TARGET pairs")
        targets[model] = target
    args.expected_targets = targets
    return args


def run(args) -> int:
    deadline = time.monotonic() + args.timeout_seconds
    artifacts = create_artifact_directory(args.artifact_dir)
    print(f"Bedrock browser smoke artifacts: {artifacts}", flush=True)
    evidence = Evidence(artifacts, {})
    evidence.json("result.json", {"status": "started", "retry_performed": False})
    evidence.text("backend.log", "Backend has not started.\n")
    evidence.json("runtime-options.json", {"not_fetched": True})
    command = [sys.executable, str(Path(__file__).resolve()), "--worker", "--artifact-dir", str(artifacts), "--timeout-seconds", str(args.timeout_seconds), "--deadline", str(deadline), "--browser-channel", args.browser_channel]
    command.extend(["--models", *args.models, "--excluded-providers", *args.excluded_providers])
    command.extend(["--expected-default", args.expected_default,
        "--expected-targets", *(f"{model}={target}" for model, target in args.expected_targets.items())])
    if args.exact_catalog:
        command.append("--exact-catalog")
    if args.headful:
        command.append("--headful")
    if args.verify_runtime_settings:
        command.append("--verify-runtime-settings")
    process = None
    result = 1
    try:
        with (artifacts / "runner.log").open("w") as log:
            process = subprocess.Popen(command, cwd=REPO_ROOT, stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
            try:
                result = process.wait(timeout=remaining(deadline - min(1, args.timeout_seconds / 10), args.timeout_seconds))
                if result and not (artifacts / "failure.txt").exists():
                    evidence.stage = "worker_exit"
                    evidence.failure(RuntimeError(f"Smoke worker exited with status {result}; inspect runner.log"), page=None)
            except subprocess.TimeoutExpired as error:
                evidence.stage = "supervisor_deadline"
                # Preserve cached state and screenshots already written by the worker.
                if not (artifacts / "failure.txt").exists():
                    evidence.failure(error, page=None)
                result = 1
    except BaseException as error:
        evidence.failure(error, page=None)
        result = 1
    finally:
        if process is not None:
            try:
                os.killpg(process.pid, signal.SIGKILL)
            except ProcessLookupError:
                pass
    if result == 0:
        print(f"PASS Bedrock provider browser smoke; artifacts={artifacts}")
    else:
        print(f"FAIL Bedrock provider browser smoke; artifacts={artifacts}; no retry performed")
    return int(result != 0)


if __name__ == "__main__":
    arguments = parse_args()
    raise SystemExit(worker(arguments) if arguments.worker else run(arguments))
