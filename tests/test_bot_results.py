"""What the model is told about requests that are still running."""

import json

import pytest

from realtime_voice.bot_results import running, short_request, with_running

OTHER = "List the entries in the Other category on the December 2026 expense sheet, with amounts, and explain the total."
JOKE = {"role": "user", "content": "While that's happening, can you tell me a joke?"}


def sent(call_id, request, status="working"):
    return [
        {"role": "assistant", "content": "Let me look.", "tool_calls": [
            {"id": call_id, "type": "function",
             "function": {"name": "delegate", "arguments": json.dumps({"request": request})}}]},
        {"role": "tool", "tool_call_id": call_id, "content": json.dumps({"result": "On it.", "status": status})},
    ]


def update(request, verb="finished"):
    return {"role": "user", "content": f"[Mochi update] Expense {verb}: {short_request(request)}. Result: **Other** = 17,283"}


@pytest.mark.parametrize("status", ["working", "queued"])
def test_a_running_request_is_named_beside_the_users_newest_words(status):
    messages = [*sent("c1", OTHER, status), JOKE]
    shown = with_running(messages)
    assert shown[-1]["content"].startswith(JOKE["content"]) and OTHER in shown[-1]["content"]
    assert shown[:-1] == messages[:-1]
    assert messages[-1] == JOKE  # The conversation itself is not changed.


@pytest.mark.parametrize("status", ["done", "failed", "unknown", "not_sent", "needs_confirmation"])
def test_only_accepted_requests_are_running(status):
    messages = [*sent("c1", OTHER, status), JOKE]
    assert with_running(messages) is messages


@pytest.mark.parametrize("verb", ["finished", "failed", "has an unknown outcome"])
def test_an_update_ends_its_own_request_only(verb):
    messages = [*sent("c1", OTHER), *sent("c2", "Check the weather."), update("Check the weather.", verb), JOKE]
    assert running(messages) == [OTHER]
    assert running([*messages, update(OTHER, verb)]) == []


def test_one_update_ends_one_of_two_equal_requests():
    messages = [*sent("c1", OTHER), *sent("c2", OTHER), update(OTHER)]
    assert running(messages) == [OTHER]


def test_a_reworded_request_ends_when_it_is_the_only_one():
    assert running([*sent("c1", OTHER), update("Something else")]) == []
    both = [*sent("c1", OTHER), *sent("c2", "Check the weather."), update("Something else")]
    assert running(both) == [OTHER, "Check the weather."]


def test_a_second_update_about_finished_work_ends_nothing_else():
    messages = [*sent("c1", "Email Sam."), update("Email Sam.", "needs approval in chat"), *sent("c2", OTHER)]
    assert running([*messages, update("Email Sam.")]) == [OTHER]


def test_the_note_never_lands_on_an_update():
    messages = [JOKE, *sent("c1", OTHER), *sent("c2", "Check the weather."), update("Check the weather.")]
    shown = with_running(messages)
    assert OTHER in shown[0]["content"] and shown[-1] == messages[-1]


def test_unreadable_messages_are_ignored():
    messages = [{"role": "assistant", "content": None, "tool_calls": [{"id": "x", "function": {"arguments": "{"}}]},
                {"role": "tool", "tool_call_id": "x", "content": "plain"}, {"role": "user", "content": [{"type": "text"}]}]
    assert with_running(messages) is messages


def test_the_engine_request_carries_the_note(monkeypatch):
    handlers = pytest.importorskip("speech_to_speech.LLM.chat_completions_language_model")
    from realtime_voice import llm_output

    handler, seen = handlers.ChatCompletionsApiModelHandler, []
    for name in ("_build_extra_body", "_iter_stream_events"):
        monkeypatch.setattr(handler, name, getattr(handler, name), raising=False)
    monkeypatch.setattr(handler, "_request", lambda self, api_input, kwargs, *, client=None: seen.append(api_input))
    llm_output.install()
    handler._request(type("Fake", (), {"stream": True})(), [*sent("c1", OTHER), JOKE], {})
    assert OTHER in seen[0][-1]["content"]
