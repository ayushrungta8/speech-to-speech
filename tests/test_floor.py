import asyncio
import base64
from types import SimpleNamespace

import numpy as np
import pytest

from realtime_voice import floor as floor_module
from realtime_voice.floor import RATE, Floor, PacedPlayer, is_acknowledgment
from realtime_voice.gemini_live import GeminiSession


@pytest.mark.parametrize("text", [
    "Okay.", "Okay?", "Yeah, yeah.", "I see.", "Got it!", "Mm-hmm.", "uh-huh", "Hmm.", "Haan", "haan ji", "Achha, theek hai.",
    "हाँ।", "अच्छा, ठीक है", "Right, okay",
])
def test_listener_acknowledgments(text):
    assert is_acknowledgment(text)


@pytest.mark.parametrize("text", [
    "", "No.", "Stop", "wait", "okay stop", "Yeah but Saturday", "nahi", "नहीं", "huh?", "what?", "okay okay okay okay okay",
    "it", "ruko", "I",
])
def test_words_that_take_the_floor(text):
    assert not is_acknowledgment(text)


def overlap(scenario, seconds=1.0, text="It opens at nine.", generating=False):
    """Play *seconds* of speech, run *scenario* 100 ms in, and return what the client received."""
    async def run():
        sent, cancelled = [], []

        async def send_audio(pcm):
            sent.append(pcm)

        async def send_message(content):
            sent.append(content)

        active = [generating]

        def cancel():
            if active[0]:
                active[0] = False
                cancelled.append(True)

        floor = Floor(PacedPlayer(send_audio, send_message), lambda: active[0], cancel)
        floor.reply_text = text
        floor.player.audio(np.full(int(RATE * seconds), 1000, np.int16).tobytes(), "reply")
        floor.player.message({"turnComplete": True})
        task = asyncio.create_task(floor.player.run())
        await asyncio.sleep(0.1)
        await scenario(floor, sent)
        task.cancel()
        floor.close()
        return floor, sent, cancelled
    return asyncio.run(run())


def seconds_of(sent):
    return sum(len(item) for item in sent if isinstance(item, bytes)) / 2 / RATE


def test_acknowledgment_pauses_then_finishes_the_reply():
    async def scenario(floor, sent):
        floor.speech_started("t2")
        await asyncio.sleep(0.05)
        held = seconds_of(sent)
        await asyncio.sleep(0.3)
        assert seconds_of(sent) == held < 0.5
        floor.speech_stopped("t2")
        assert floor.transcript("t2", "haan") is False
        await asyncio.sleep(1.0)

    floor, sent, cancelled = overlap(scenario)
    # Everything is delivered, plus the 50 ms that was faded out and repeated.
    assert seconds_of(sent) == pytest.approx(1.05)
    assert sent[-1] == {"turnComplete": True}
    assert {"interrupted": True} not in sent and not cancelled


def test_correction_stops_and_reports_only_heard_speech():
    async def scenario(floor, sent):
        floor.speech_started("t2")
        await asyncio.sleep(0.3)
        assert floor.transcript("t2", "No, Saturday") is True
        await asyncio.sleep(0.05)

    floor, sent, cancelled = overlap(scenario, generating=True)
    assert sent[-2:] == [{"interrupted": True}, {"turnComplete": True}]
    assert cancelled == [True]
    assert 200 <= floor.heard["reply"] <= 400


def test_yes_answers_a_question():
    async def scenario(floor, sent):
        floor.speech_started("t2")
        assert floor.transcript("t2", "yes") is True

    floor, _, _ = overlap(scenario, text="Shall I book it?")
    assert floor.heard is not None


def test_noise_resumes_and_sustained_speech_yields_without_words(monkeypatch):
    monkeypatch.setattr(floor_module, "SUSTAINED_SPEECH_SECONDS", 0.05)
    monkeypatch.setattr(floor_module, "UNDECIDED_SECONDS", 0.1)

    async def noise(floor, sent):
        floor.speech_started("t2")
        floor.speech_stopped("t2")
        await asyncio.sleep(0.15)
        assert not floor.player.paused

    async def sustained(floor, sent):
        floor.speech_started("t2")
        await asyncio.sleep(0.1)

    assert overlap(noise)[0].heard is None
    assert {"interrupted": True} in overlap(sustained)[1]


def test_second_interruption_still_works_after_the_first_had_no_transcript():
    async def scenario(floor, sent):
        for turn in ("t2", "t3"):
            floor.speech_started(turn)
            floor.yield_floor("sustained speech")
            await asyncio.sleep(0.02)
            floor.player.audio(bytes(RATE), "next")
            await asyncio.sleep(0.02)

    _, sent, _ = overlap(scenario)
    assert sent.count({"interrupted": True}) == 2


def test_speech_outside_a_reply_is_untouched():
    async def run():
        floor = Floor(PacedPlayer(None, None), lambda: False, None)
        floor.speech_started("t1")
        return floor.transcript("t1", "okay"), floor.heard
    assert asyncio.run(run()) == (True, None)


def test_tool_calls_are_not_delayed_behind_paced_speech():
    async def run():
        sent = []

        class Engine:
            id = "call"

            async def events(self):
                yield {"type": "response_started"}
                yield {"type": "audio", "pcm": bytes(2 * RATE), "item_id": "a"}
                yield {"type": "tool_call", "call_id": "c", "name": "weather", "arguments": "{}"}

        class Client:
            async def send_json(self, message):
                sent.append(message)

        bridge = GeminiSession(Engine(), {})
        floor = bridge.attach_floor(Client())
        await bridge.send_events(Client())
        task = asyncio.create_task(floor.player.run())
        await asyncio.sleep(0.02)
        task.cancel()
        floor.close()
        return sent
    sent = asyncio.run(run())
    assert "toolCall" in sent[0]
    assert base64.b64decode(sent[1]["serverContent"]["modelTurn"]["parts"][0]["inlineData"]["data"])


def test_engine_waits_for_the_cancel_then_keeps_only_heard_words(monkeypatch):
    service_module = pytest.importorskip("speech_to_speech.api.openai_realtime.service")
    from speech_to_speech.pipeline.events import TranscriptionCompletedEvent
    from speech_to_speech.pipeline.speculative_turns import TurnOutputHeld

    delivered, truncated = [], []
    service_class = service_module.RealtimeService
    monkeypatch.setattr(service_class, "dispatch_pipeline_event", lambda self, conn, event: delivered.append(event.transcript))
    floor_module.install()
    state = SimpleNamespace(in_response=True, response_pending=False)
    service = SimpleNamespace(
        _is_stale_turn_event=lambda event: False, _state=lambda conn: state,
        handle_conversation_item_truncate=lambda conn, event: truncated.append((event.item_id, event.audio_end_ms)),
    )

    async def scenario(floor, sent):
        monkeypatch.setitem(Floor.registry, "call", floor)
        floor.speech_started("t2")
        words = TranscriptionCompletedEvent(transcript="No, Saturday", turn_id="t2", turn_revision=0)
        with pytest.raises(TurnOutputHeld):
            service_class.dispatch_pipeline_event(service, "call", words)
        assert not delivered
        state.in_response = False
        service_class.dispatch_pipeline_event(service, "call", words)
        floor.player.audio(bytes(RATE), "next")
        floor.speech_started("t3")
        nod = TranscriptionCompletedEvent(transcript="haan", turn_id="t3", turn_revision=0)
        service_class.dispatch_pipeline_event(service, "call", nod)

    overlap(scenario)
    assert delivered == ["No, Saturday", ""]
    assert [item for item, _ in truncated] == ["reply"]
