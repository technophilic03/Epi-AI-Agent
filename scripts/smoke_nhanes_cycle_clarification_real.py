#!/usr/bin/env python3.12
"""One real browser/model attempt: clarify missing cycles, then reuse the answer.

The shared production-factory driver enforces a 296-second watchdog and records
API state, checkpoints, screenshots, page text and traceback. No extraction is
approved and no provider dependency is stubbed.
"""
from __future__ import annotations

from pathlib import Path
import re
import sys

if __name__ == "__main__":
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from scripts.review_continuation_smoke import main
from scripts.smoke_nhanes_mcp_extraction_real import MODEL, record
from scripts.smoke_nhanes_mcp_only_real import PROMPT_LABEL, assert_no_participant_data, identity
from scripts.smoke_nhanes_python_extraction_real import prepare_environment
from scripts.smoke_unfulfillable_plan_revision_real import checkpoint_state

EXPLANATION = (
    "Explain briefly what an NHANES survey cycle means. This is a general explanation only; "
    "do not choose a release, retrieve participant data, or plan an analysis."
)
QUESTION = (
    "Using NHANES, prepare a participant-level dataset containing participant ID, age, "
    "and the original sex code. Show me the dataset plan for approval before extraction. "
    "No statistical analysis."
)
ANSWER = (
    "Use NHANES 2015-2016 for this request and its revisions. Return SEQN, RIDAGEYR and "
    "RIAGENDR from DEMO_I, with no filters. Show me the plan; do not extract yet."
)
REVISION = "Keep the same survey cycle and fields. Restrict eligibility to age 40 or older, and show me the revised plan."


def exercise(page, conversation, out, stage):
    from playwright.sync_api import expect
    from epi_agent.artifacts import StateArtifactStore, dataset_plan_from_artifact
    from epi_agent.protocol import ArtifactRef

    def timeout():
        return min(8000, conversation.remaining_ms())

    def send(text):
        prompt = page.get_by_label(PROMPT_LABEL)
        expect(prompt).to_be_enabled(timeout=timeout())
        prompt.fill(text, timeout=timeout())
        page.get_by_role("button", name="Send", exact=True).click(timeout=timeout())

    def snapshot(label, state):
        record(out / f"{label}-state.json", state)
        raw = checkpoint_state(conversation.checkpoint, conversation.thread, out / f"{label}-checkpoint.json")
        store = StateArtifactStore.from_state(raw)
        assert_no_participant_data(out, state, store, label)
        return raw, store

    def calls(raw):
        return [call for message in raw["messages"] for call in getattr(message, "tool_calls", ())]

    page.get_by_label("Model", exact=True).select_option(MODEL, timeout=timeout())
    send(EXPLANATION)
    conversation.wait_for_thread()
    conversation.wait_done()
    explained = conversation.state()
    raw, _ = snapshot("general-explanation", explained)
    assert not any(call["name"] == "general-request_clarification" for call in calls(raw))
    assert not any(call["name"].startswith(("nhanes-", "dbrag-")) for call in calls(raw))
    answers = [message for message in explained["conversation"] if message["role"] == "assistant"]
    assert answers and re.search(r"cycle|survey", " ".join(message["text"] for message in answers), re.I)
    explanation = page.locator(f"#message-{answers[-1]['id']}")
    expect(explanation).to_be_visible(timeout=timeout())
    assert re.search(r"cycle|survey", explanation.inner_text(timeout=timeout()), re.I)
    stage("general_explanation_without_cycle_pause")

    send(QUESTION)
    clarification_state = conversation.wait_review("agent_clarification", "cycle-clarification")
    raw, _ = snapshot("cycle-clarification", clarification_state)
    clarification = clarification_state["active_interrupt"]
    text = " ".join([clarification["question"], clarification.get("reason") or "",
                     *(option["label"] for option in clarification["options"])])
    assert re.search(r"cycle|release|year", clarification["question"], re.I)
    assert re.search(
        r"not (?:an? )?exhaustive|non[- ]exhaustive|not limited|"
        r"(?:other|another|any) (?:enabled |supported |available )?(?:NHANES )?(?:cycles?|releases?|combinations?)",
        text, re.I,
    ), text
    assert not any(call["name"].startswith(("nhanes-", "dbrag-")) for call in calls(raw)), "Discovery preceded cycle choice"
    panel = page.get_by_role("region", name="Clarification needed", exact=True)
    expect(panel.get_by_text(clarification["question"], exact=True)).to_be_visible(timeout=timeout())
    page.screenshot(path=str(out / "cycle-clarification.png"), timeout=timeout())
    stage("cycle_pause_before_discovery", question=clarification["question"], choices_text=text)

    panel.get_by_role("radio", name="Provide feedback", exact=True).check(timeout=timeout())
    panel.get_by_label("Feedback", exact=True).fill(ANSWER, timeout=timeout())
    panel.get_by_role("button", name="Continue", exact=True).click(timeout=timeout())
    state = conversation.wait_review("dataset_plan_review", "selected-cycle-plan", after=clarification["id"])

    def verify_plan(label, state, *, revised=False):
        import duckdb
        import pandas as pd
        from epi_agent.db_rag.tools import _plan_output_fields
        from epi_agent.nhanes_mcp.transform import compile_plan

        raw, store = snapshot(label, state)
        review = state["active_interrupt"]
        stored = store.require(ArtifactRef(**identity(review["artifact"])))
        plan = dataset_plan_from_artifact(stored)
        assert plan.study_id == "nhanes-2015-2016" and set(plan.source_codebooks) == {"DEMO_I"}
        fields = _plan_output_fields(plan)
        assert {(field.source, field.table, field.column) for field in fields} == {
            ("blackswan-2015-2016", "DEMO_I", column) for column in ("SEQN", "RIDAGEYR", "RIAGENDR")
        }
        if not revised:
            assert not plan.filters, "The unfiltered initial request gained eligibility conditions"
        books = {table: store.require(reference).content for table, reference in plan.source_codebooks.items()}
        query, _, _ = compile_plan(plan, "blackswan-2015-2016", books)
        probe = pd.DataFrame({"SEQN": [1, 2, 3, 4, 5], "RIDAGEYR": [19, 39, 40, 80, None], "RIAGENDR": [1, 2, 1, 2, 1]})
        identifier, = [field.output_column or field.column for field in fields if field.column == "SEQN"]
        with duckdb.connect(config={"threads": 1, "enable_external_access": False}) as connection:
            connection.register("DEMO_I", probe)
            selected = sorted(connection.execute(query).fetchdf()[identifier].tolist())
        assert selected == ([3, 4] if revised else [1, 2, 3, 4, 5]), "The review ignored the requested eligibility"
        clarifications = [call for call in calls(raw) if call["name"] == "general-request_clarification"]
        assert len(clarifications) == 1, "The answered cycle question was reopened"
        panel = page.get_by_role("region", name="Review dataset plan", exact=True)
        expect(panel).to_be_visible(timeout=timeout())
        page.screenshot(path=str(out / f"{label}.png"), timeout=timeout())
        stage(label, study_id=plan.study_id, plan=identity(review["artifact"]))
        return review

    first = verify_plan("explicit_cycle_answer_accepted", state)
    page.get_by_label("Revision feedback", exact=True).fill(REVISION, timeout=timeout())
    page.get_by_role("button", name="Request revision", exact=True).click(timeout=timeout())
    revised = conversation.wait_review("dataset_plan_review", "reused-cycle-plan", after=first["id"])
    assert identity(revised["active_interrupt"]["artifact"]) != identity(first["artifact"])
    verify_plan("cycle_choice_reused_for_revision", revised, revised=True)
    page.get_by_role("button", name="Cancel review", exact=True).click(timeout=timeout())
    conversation.wait_until(lambda: conversation.state()["active_interrupt"] is None, "review cancellation")
    snapshot("cancelled-without-extraction", conversation.state())
    stage("cancelled_without_extraction")


if __name__ == "__main__":
    main("nhanes_cycle_clarification", exercise_callback=exercise, initial_request=QUESTION,
         prepare_environment=prepare_environment, require_empty=True)
