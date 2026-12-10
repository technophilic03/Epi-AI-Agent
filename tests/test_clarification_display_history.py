import json

import pytest
from langchain_core.messages import AIMessage, HumanMessage

from graph.conversation_events import (
    append_conversation_event, build_assistant_event, build_attachment_event, build_clarification_exchange_event,
    build_review_decision_event, build_user_event,
)
from utils.display_history import build_display_history


def user(turn="turn"):
    return build_user_event(actor="api", user_turn_hash=turn, text="Prepare the dataset")


def exchange(interrupt="first", answer="Use the available fields", turn="turn"):
    return build_clarification_exchange_event(
        actor="epi_agent", user_turn_hash=turn, interrupt_id=interrupt,
        question="Which fields?", reason="", answer=answer,
    )


def assistant(text, status="done", turn="turn"):
    return build_assistant_event(actor="epi_agent", user_turn_hash=turn, text=text, status=status)


def restored(*events):
    state = {}
    for event in events:
        state = append_conversation_event(state, event)
    return json.loads(json.dumps(state))


def projected(state):
    before = json.dumps(state)
    history = build_display_history(state)
    assert json.dumps(state) == before
    return history


def traces(history):
    return [trace for message in history for trace in message.additional_kwargs.get("clarifications", [])]


def test_answer_is_visible_before_any_assistant_final():
    state = restored(user(), exchange())
    history = projected(state)
    assert [trace["answer"] for trace in traces(history)] == ["Use the available fields"]
    request, carrier = history
    event = state["artifacts"]["conversation_events"][-1]
    assert isinstance(request, HumanMessage)
    assert isinstance(carrier, AIMessage) and carrier.content == ""
    assert carrier.id == event["event_id"]
    assert carrier.additional_kwargs["created_at"] == event["created_at"]
    assert traces(history) == [{key: event[key] for key in ("interrupt_id", "question", "reason", "answer")}]


@pytest.mark.parametrize("status", ["cancelled", "error"])
def test_ending_without_a_visible_final_retains_answer(status):
    cancel = build_review_decision_event(actor="api", user_turn_hash="turn", review_kind="dataset_plan_review",
                                         decision="cancel", text="Cancel")
    state = restored(user(), exchange(), cancel, assistant(" ", status))
    assert [(msg.content, len(traces([msg]))) for msg in projected(state)] == [
        ("Prepare the dataset", 0), ("", 1),
    ]


def test_exchanges_use_last_displayed_later_final_in_their_own_user_segment():
    state = restored(user(), assistant("Preceding final"), exchange(), user(), exchange("second", "Second"),
                     assistant("Earlier result"), exchange("third", "Third"), assistant("Final result"),
                     assistant(" "), exchange("fourth", "Fourth"), assistant("Unrelated", turn="different"))
    events = state["artifacts"]["conversation_events"]
    assert [(msg.id, [t["interrupt_id"] for t in traces([msg])]) for msg in projected(state)] == [
        (events[i]["event_id"], ids) for i, ids in (
            (0, []), (1, []), (2, ["first"]), (3, []), (5, []), (7, ["second", "third"]),
            (9, ["fourth"]), (10, []),
        )
    ]


def test_legacy_id_is_stable_after_restore_and_empty_hash_cannot_match_final():
    state = restored(user(), exchange(turn=None), assistant("Final result", turn=None))
    del state["artifacts"]["conversation_events"][1]["event_id"]
    history = projected(state)
    request, carrier, final = history
    assert carrier.id and carrier.id == projected(json.loads(json.dumps(state)))[1].id
    assert carrier.content == "" and not traces([request, final])
    assert traces([carrier])[0]["interrupt_id"] == "first"


@pytest.mark.parametrize(("field", "invalid"), [
    ("reason", None), ("interrupt_id", " "), ("answer", ""), ("question", []),
])
def test_malformed_exchanges_do_not_create_carriers(field, invalid):
    state = restored(user(), exchange())
    state["artifacts"]["conversation_events"][-1][field] = invalid
    request, = projected(state)
    assert not traces([request])


def test_eventless_history_preserves_existing_messages():
    messages = [HumanMessage(content="Earlier request"), AIMessage(content="Earlier answer")]
    assert build_display_history({"messages": messages}) == messages


@pytest.mark.parametrize("status", ["pending_review", "active"])
def test_only_a_visible_attachment_can_make_an_empty_response_a_carrier(status):
    state = restored(user(), exchange(), assistant(""))
    events = state["artifacts"]["conversation_events"]
    final_id = events[-1]["event_id"]
    state = append_conversation_event(state, build_attachment_event(
        actor="epi_agent", user_turn_hash="turn", artifact_id="dataset",
        relationship="output", parent_event_id=final_id,
    ))
    state["artifacts"]["datasets"] = {"dataset": {"kind": "subset", "status": status}}
    _, carrier = projected(state)
    assert traces([carrier])[0]["answer"] == "Use the available fields"
    if status == "active":
        assert carrier.id == final_id and carrier.additional_kwargs["attachments"][0]["id"] == "dataset"
    else:
        assert carrier.id == events[1]["event_id"] and not carrier.additional_kwargs.get("attachments")


def test_multiple_pending_choices_keep_their_positions_around_commentary():
    state = restored(user(), exchange(), assistant("I will check that.", "commentary"), exchange("second", "Next"))
    events = state["artifacts"]["conversation_events"]
    history = projected(state)
    assert [msg.id for msg in history] == [event["event_id"] for event in events]
    assert [msg.content for msg in history] == ["Prepare the dataset", "", "I will check that.", ""]
    assert [trace["answer"] for trace in traces(history)] == ["Use the available fields", "Next"]


def test_interim_trace_does_not_publish_attachments_linked_to_a_nondisplayed_exchange():
    state = restored(user(), exchange())
    event = state["artifacts"]["conversation_events"][-1]
    state = append_conversation_event(state, build_attachment_event(
        actor="epi_agent", user_turn_hash="turn", artifact_id="dataset",
        relationship="output", parent_event_id=event["event_id"],
    ))
    state["artifacts"]["datasets"] = {"dataset": {"kind": "subset", "status": "active"}}
    _, carrier = projected(state)
    assert traces([carrier])[0]["interrupt_id"] == "first"
    assert not carrier.additional_kwargs.get("attachments")


@pytest.mark.parametrize("second_turn", [None, "other"])
def test_a_final_cannot_move_an_answer_past_a_later_exchange(second_turn):
    state = restored(user(), exchange(), exchange("second", "Next", turn=second_turn),
                     assistant("First result"))
    events = state["artifacts"]["conversation_events"]
    history = projected(state)
    assert [trace["interrupt_id"] for trace in traces(history)] == ["first", "second"]
    assert [(msg.id, msg.content) for msg in history] == [
        (event["event_id"], event.get("text", "")) for event in events
    ]

    if second_turn:
        state = append_conversation_event(state, assistant("Second result", turn=second_turn))
        request, first_final, second_final = projected(state)
        assert request.id == events[0]["event_id"] and first_final.id == events[-1]["event_id"]
        assert [(msg.content, [trace["interrupt_id"] for trace in traces([msg])])
                for msg in (first_final, second_final)] == [
            ("First result", ["first"]), ("Second result", ["second"]),
        ]
