"""Telling the user that a bot is still working."""

import pytest

pytest.importorskip("speech_to_speech.api.openai_realtime.websocket_router")

from realtime_voice import bot_results, gemini_live
from test_turns import PAY, UPDATE, WEATHER, on_a_call, settings  # noqa: F401


@pytest.fixture(autouse=True)
def quick(monkeypatch):
    monkeypatch.setattr(gemini_live, "CHECK_IN_SECONDS", (0.6, 0.6))
    monkeypatch.setattr(gemini_live, "CHECK_IN_QUIET_SECONDS", 0.3)


async def working(call):
    await call.user("Check the weather.")
    await call.reply(await call.asked(), "Let me check.", call=("c1", WEATHER))
    await call.tool("c1", "Started", "working")


@on_a_call
async def test_a_silent_wait_is_broken_twice_and_then_left_alone(call):
    await working(call)
    await call.silent(0.3)
    await call.reply(await call.asked("Still working on", "Check the weather."), "Still on it.")
    await call.reply(await call.asked("Still working on"), "Still going.")
    await call.silent(1.2)


@on_a_call
async def test_no_check_in_once_the_result_is_there(call):
    await working(call)
    await call.client("[Mochi update] Ryan finished: Check the weather. Result: Sunny.")
    await call.reply(await call.asked("Sunny"), "Sunny.")
    await call.silent(1.2)


@on_a_call
async def test_a_result_after_a_check_in_is_still_spoken(call):
    await working(call)
    request = await call.asked("Still working on")
    await call.client(UPDATE)
    await call.reply(request, "Still on it.")
    await call.reply(await call.asked("11 boxes"), "11 boxes.")
    await call.silent(1.2)


@on_a_call
async def test_no_check_in_while_the_user_talks(call):
    await working(call)
    await call.start()
    await call.silent(1.2)
    await call.stop()
    await call.words("Tell me a joke.")
    request = await call.asked("joke")
    assert "Still working on" not in call.seen(request)
    await call.reply(request, "Knock knock.")
    await call.asked("Still working on")


@on_a_call
async def test_a_check_in_leaves_a_held_request_alone(call):
    await working(call)
    await call.user("Pay Rahul fifteen thousand.")
    await call.reply(await call.asked(), call=("pay", PAY))
    await call.read_back()
    await call.silent(1.2)
    assert call.bridge.confirmation.held is not None


@on_a_call
async def test_a_quick_answer_needs_no_check_in(call):
    await call.user("Check the weather.")
    await call.reply(await call.asked(), "Let me check.", call=("c1", WEATHER))
    await call.tool("c1", "Sunny")
    await call.reply(await call.asked("Sunny"), "Sunny.")
    await call.silent(1.2)


def test_an_update_settles_only_its_own_job():
    jobs = {"a": "Check the weather.", "b": "Count the boxes."}
    bot_results.settle("[Mochi update] Ryan finished: something else. Result: x", jobs)
    assert len(jobs) == 2
    bot_results.settle("[Mochi update] Ryan finished: Count the boxes. Result: 11", jobs)
    assert list(jobs) == ["a"]
    bot_results.settle("[Mochi update] Ryan finished: reworded. Result: Sunny", jobs)
    assert not jobs
