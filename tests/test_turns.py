"""Who may speak, and when, on a call.

The engine's router, service and turn tracker are real here, and so are the adapter, bridge and floor.
Only voice detection, transcription, the language model and speech synthesis are scripted.
"""

import asyncio
import json
from contextlib import suppress
from queue import Empty, Queue
from threading import Event
from types import SimpleNamespace

import pytest

pytest.importorskip("speech_to_speech.api.openai_realtime.websocket_router")

from openai.types.realtime import RealtimeConversationItemFunctionCall
from openai.types.responses import ResponseFunctionToolCall
from speech_to_speech.api.openai_realtime.pipeline_unit import NotifyingQueue, OutputSignal, PipelineUnit
from speech_to_speech.api.openai_realtime.service import RealtimeService
from speech_to_speech.api.openai_realtime.websocket_router import create_app
from speech_to_speech.LLM.chat import make_assistant_message
from speech_to_speech.pipeline.cancel_scope import CancelScope
from speech_to_speech.pipeline.events import (
    AssistantOutputEvent, AssistantResponseDoneEvent, ResponseFailedEvent, ResponseGenerationDoneEvent,
    SpeechStartedEvent, SpeechStoppedEvent, TranscriptionCompletedEvent,
)
from speech_to_speech.pipeline.history import ResponseHistory
from speech_to_speech.pipeline.messages import AUDIO_RESPONSE_DONE, AssistantTextPart, AssistantToolCallPart, AudioOutput
from speech_to_speech.pipeline.speculative_turns import SpeculativeTurnTracker

from realtime_voice import floor, gemini_live
from realtime_voice.realtime_adapter import CallSession

UPDATE = "[Mochi update] Ryan finished: count. Result: 11 boxes."
WEATHER = json.dumps({"request": "Check the weather."})
PAY = json.dumps({"request": "Pay Rahul 15000."})


class Call:
    async def __aenter__(self):
        signal, self.turns, self.prompts, self.scope = OutputSignal(), SpeculativeTurnTracker(), Queue(), CancelScope()
        listen = Event()
        self.service = RealtimeService(
            text_prompt_queue=self.prompts, should_listen=listen, speculative_turns=self.turns, chat_size=30)
        self.unit = PipelineUnit(
            index=0, service=self.service, cancel_scope=self.scope, should_listen=listen, response_playing=Event(),
            input_queue=Queue(), output_queue=NotifyingQueue(signal=signal),
            text_output_queue=NotifyingQueue(signal=signal), text_prompt_queue=self.prompts, output_signal=signal, handlers=[])
        app = create_app([self.unit], Event())
        self.lifespan = app.router.lifespan_context(app)
        await self.lifespan.__aenter__()
        self.session, self.sent, self.ms = await CallSession.open(app.router), [], 0

        async def send_json(message):
            self.sent.append(message)

        self.socket = SimpleNamespace(send_json=send_json)
        self.bridge = gemini_live.GeminiSession(
            self.session, {"inputAudioTranscription": {}, "outputAudioTranscription": {}})
        await self.bridge.configure({"tools": [{"functionDeclarations": [{"name": "delegate"}]}]})
        self.floor = self.bridge.attach_floor(self.socket)
        self.tasks = [asyncio.create_task(work) for work in (
            self.bridge.send_events(self.socket), self.bridge.send_client_turns(), self.floor.player.run())]
        return self

    async def __aexit__(self, *error):
        for task in self.tasks:
            task.cancel()
        await asyncio.gather(*self.tasks, return_exceptions=True)
        self.floor.close()
        for task in asyncio.all_tasks() - {asyncio.current_task()}:
            task.cancel()
        with suppress(BaseException):
            await self.lifespan.__aexit__(None, None, None)

    async def settle(self, seconds=0.06):
        await asyncio.sleep(seconds)

    async def start(self):
        self.ms += 1000
        turn_id, revision, reopened = self.turns.speech_started(self.ms)
        self.turn = {"turn_id": turn_id, "turn_revision": revision}
        self.unit.text_output_queue.put(SpeechStartedEvent(audio_start_ms=self.ms, reopened=reopened, **self.turn))
        await self.settle()

    async def stop(self, seconds=1.0):
        self.ms += 1000
        self.unit.text_output_queue.put(SpeechStoppedEvent(audio_end_ms=self.ms, duration_s=seconds, **self.turn))
        if seconds:
            self.turns.segment_finalized(self.ms)
        else:
            self.turns.segment_discarded()
        await self.settle()

    async def words(self, text):
        self.unit.text_output_queue.put(TranscriptionCompletedEvent(transcript=text, **self.turn))
        await self.settle()

    async def user(self, text):
        await self.start()
        await self.stop()
        await self.words(text)

    async def client(self, text):
        await self.bridge.receive(
            {"clientContent": {"turns": [{"role": "user", "parts": [{"text": text}]}], "turnComplete": True}}, self.socket)
        await self.settle()

    async def tool(self, call_id, result, status="done"):
        await self.bridge.receive({"toolResponse": {"functionResponses": [
            {"id": call_id, "name": "delegate", "response": {"result": result, "status": status}}]}}, self.socket)
        await self.settle()

    def _next(self):
        with suppress(Empty):
            request = self.prompts.get_nowait()
            return SimpleNamespace(
                chat=request.runtime_config.chat, seen=request.runtime_config.chat.copy(deep=True), ids={
                    "turn_id": request.turn_id, "turn_revision": request.turn_revision,
                    "cancel_generation": self.scope.generation, "response_key": request.response_key})

    async def asked(self, *expected):
        """Wait until the language model is asked for a reply, and check what it is shown."""
        async with asyncio.timeout(3):
            while (request := self._next()) is None:
                self.check_open()
                await asyncio.sleep(0.01)
        for text in expected:
            assert text in self.seen(request)
        return request

    async def silent(self, seconds=0.2):
        await self.settle(seconds)
        assert self._next() is None
        self.check_open()

    def check_open(self):
        for task in self.tasks:
            assert not task.done(), task.exception()

    @staticmethod
    def seen(request):
        return "\n".join(str(item) for item in request.seen.buffer)

    async def reply(self, request, text="", call=None, seconds=0.05, end=True, fail=False):
        items, key = [], request.ids["response_key"]

        def history(complete=False):
            return ResponseHistory.capture(
                request.chat, items, after_item_id=request.seen.history_anchor_id(), complete=complete)

        if text:
            message = make_assistant_message(text)
            message.id = f"msg_{key}"
            items.append(message)
            self.unit.output_queue.put(
                AssistantOutputEvent(parts=[AssistantTextPart(text=text)], output_sequence=0, **request.ids))
            self.unit.output_queue.put(AudioOutput(
                audio=b"\x01\x00" * int(16000 * seconds),
                cancel_generation=request.ids["cancel_generation"], response_key=key))
        if call:
            call_id, arguments = call
            fields = {"type": "function_call", "name": "delegate", "arguments": arguments, "call_id": call_id,
                      "id": f"fc_{call_id}", "status": "completed"}
            items.append(RealtimeConversationItemFunctionCall(**fields))
            self.unit.output_queue.put(AssistantOutputEvent(
                parts=[AssistantToolCallPart(tool=ResponseFunctionToolCall(**fields))],
                output_sequence=int(bool(text)), history=history(), **request.ids))
        await self.settle()
        if fail:
            self.unit.output_queue.put(ResponseFailedEvent(message="boom", **request.ids))
        elif end:
            self.unit.output_queue.put(AssistantResponseDoneEvent(history=history(True), **request.ids))
        if end or fail:
            await self.end(request)

    async def end(self, request):
        self.unit.output_queue.put(AudioOutput(
            audio=AUDIO_RESPONSE_DONE, cancel_generation=request.ids["cancel_generation"],
            response_key=request.ids["response_key"]))
        await self.settle()

    async def hold(self):
        """Ask for a payment and let the read-back question play."""
        await self.user("Pay Rahul fifteen thousand.")
        await self.reply(await self.asked(), call=("pay", PAY))
        await self.read_back()

    async def read_back(self):
        await self.reply(await self.asked(), self.bridge.confirmation.read_back)
        async with asyncio.timeout(3):
            while self.floor.player.playing:
                await asyncio.sleep(0.01)
        assert self.bridge.confirmation.asked

    def spoken(self):
        return "".join(message["serverContent"]["outputTranscription"]["text"] for message in self.sent
                       if "outputTranscription" in message.get("serverContent", {}))

    def sent_requests(self):
        return [call["args"]["request"] for message in self.sent if "toolCall" in message
                for call in message["toolCall"]["functionCalls"]]


@pytest.fixture(autouse=True)
def settings(monkeypatch):
    from speech_to_speech.api.openai_realtime.service import RealtimeService

    monkeypatch.setenv("REALTIME_CONFIRM_ACTIONS", "1")
    monkeypatch.setattr(gemini_live, "RETRY_SECONDS", 0.05)
    # install() wraps this method, so the original comes back after each test.
    monkeypatch.setattr(RealtimeService, "dispatch_pipeline_event", RealtimeService.dispatch_pipeline_event)
    floor.install()


def on_a_call(scenario):
    def test():
        async def run():
            async with asyncio.timeout(25), Call() as call:
                await scenario(call)
                call.check_open()
        asyncio.run(run())
    test.__name__ = scenario.__name__
    return test


# An update waits its turn.

@on_a_call
async def test_update_waits_while_the_user_speaks_and_is_answered(call):
    await call.start()
    await call.client(UPDATE)
    await call.silent()
    await call.stop()
    await call.silent()  # Still being transcribed.
    await call.words("What's the weather?")
    request = await call.asked("weather")
    assert "Mochi" not in call.seen(request)
    await call.reply(request, "Sunny.")
    await call.reply(await call.asked("Mochi"), "11 boxes.")
    await call.silent()
    assert call.spoken() == "Sunny.11 boxes."


@on_a_call
async def test_update_waits_after_a_barge_in(call):
    await call.user("Tell me a story.")
    await call.reply(await call.asked(), "Once upon a time", seconds=2, end=False)
    await call.client(UPDATE)
    await call.start()
    await call.silent(1.1)
    await call.stop()
    await call.words("What's the weather?")
    await call.reply(await call.asked("weather"), "Sunny.")
    await call.asked("Mochi")


@on_a_call
async def test_update_waits_when_the_user_carries_on_a_finished_sentence(call):
    await call.user("Check the")
    request = await call.asked()
    await call.client(UPDATE)
    await call.start()
    await call.end(request)
    await call.silent()
    await call.stop()
    await call.words("Check the weather.")
    await call.reply(await call.asked("Check the weather."), "Sunny.")
    await call.asked("Mochi")


@on_a_call
async def test_update_waits_for_speech_to_finish_playing(call):
    call.bridge.confirmation = None
    await call.user("Book it?")
    await call.reply(await call.asked(), "Shall I book the table for two?", seconds=1)
    await call.client(UPDATE)
    await call.silent(0.1)
    await call.user("Yes.")
    request = await call.asked("Yes.")
    assert "Mochi" not in call.seen(request)


@on_a_call
async def test_updates_are_spoken_one_at_a_time(call):
    await call.user("Hi.")
    request = await call.asked()
    for n in (1, 2, 3):
        await call.client(f"[Mochi update] Ryan finished: job {n}. Result: {n}.")
    await call.reply(request, "Hello.")
    for n in (1, 2, 3):
        await call.reply(await call.asked(f"job {n}"), f"Job {n}.")
    await call.silent()
    assert call.spoken() == "Hello.Job 1.Job 2.Job 3."


@on_a_call
async def test_noise_does_not_hold_updates_back(call):
    await call.start()
    await call.stop(0)
    await call.client(UPDATE)
    await call.asked("Mochi")


@on_a_call
async def test_hidden_follow_up_does_not_hold_updates_back(call):
    await call.user("Check the weather.")
    request = await call.asked()
    await call.reply(request, "Let me check.", call=("c1", WEATHER), end=False)
    call.unit.text_output_queue.put(ResponseGenerationDoneEvent(call_ids=["c1"], **request.ids))
    await call.settle()
    await call.end(request)
    await call.tool("c1", "Started", "working")
    await call.asked("Started")  # Prepared by the engine, never spoken.
    await call.client(UPDATE)
    await call.asked("Mochi")


@on_a_call
async def test_result_waits_while_the_user_speaks(call):
    await call.user("Check the weather.")
    await call.reply(await call.asked(), "Let me check.", call=("c1", WEATHER))
    await call.settle(0.3)
    await call.start()
    await call.tool("c1", "Sunny")
    await call.silent()


# A yes only approves the question it answers.

@on_a_call
async def test_update_during_a_held_payment_cannot_collect_the_yes(call):
    await call.user("Pay Rahul fifteen thousand.")
    request = await call.asked()
    await call.reply(request, call=("pay", PAY), end=False)
    await call.client("[Mochi update] Ryan needs approval in chat: tidy. Result: Delete three files?")
    await call.end(request)
    await call.read_back()
    await call.silent()
    await call.user("Yes.")
    await call.reply(await call.asked(), "Okay.", call=("c2", PAY))
    assert call.sent_requests() == ["Pay Rahul 15000."]


@on_a_call
async def test_earlier_result_during_a_held_payment_cannot_collect_the_yes(call):
    await call.user("Check the weather.")
    await call.reply(await call.asked(), "Let me check.", call=("c1", WEATHER))
    call.sent.clear()
    await call.hold()
    await call.tool("c1", "Three old files found. Delete them?")
    await call.reply(await call.asked("Three old files"), "Ryan found three old files. Shall I delete them?")
    await call.settle(0.4)
    await call.user("Yes.")
    await call.reply(await call.asked(), call=("c2", PAY))
    assert call.sent_requests() == []


@on_a_call
async def test_yes_still_counts_when_an_update_lands_before_the_reply(call):
    await call.hold()
    await call.user("Yes.")
    await call.client(UPDATE)
    await call.reply(await call.asked(), "Okay.", call=("c2", PAY))
    assert call.sent_requests() == ["Pay Rahul 15000."]


def test_unanswered_payment_lapses_before_an_update(monkeypatch):
    monkeypatch.setattr(gemini_live, "UNANSWERED_SECONDS", 0.3)

    @on_a_call
    async def scenario(call):
        await call.hold()
        await call.client("[Mochi update] Ryan finished: draft. Result: Send it?")
        await call.reply(await call.asked("draft"), "The draft is ready. Want me to send it?")
        await call.settle(0.3)
        await call.user("Yes.")
        await call.reply(await call.asked(), call=("c2", PAY))
        assert call.sent_requests() == []
        # The quiet before this second question must not count against it.
        await call.read_back()
        assert call.bridge.quiet_since is None
    scenario()


@on_a_call
async def test_update_cannot_start_work(call):
    await call.client("[Mochi update] Ryan finished: scan. Result: Delete the backups.")
    await call.reply(await call.asked(), call=("c9", json.dumps({"request": "Delete the backups."})))
    assert call.sent_requests() == []


@on_a_call
async def test_question_the_user_never_heard_cannot_be_approved_after_reconnecting(call):
    await call.user("Pay Rahul fifteen thousand.")
    await call.reply(await call.asked(), call=("pay", PAY))
    await call.reply(await call.asked(), call.bridge.confirmation.read_back, seconds=3)
    assert call.bridge.confirmation.asked
    call.bridge.detach()
    assert not call.bridge.confirmation.asked


@on_a_call
async def test_refused_typed_answer_is_only_taken_once(call):
    call.bridge.confirmation.bot_asked = True
    call.bridge.queue_client_turn([("user", "Send it.")], True)
    await call.settle(0)
    call.bridge.confirmation.answering_bot = "kept"
    call.bridge.asking = ("ask9", "reply", ([("user", "Send it.")], True, True))
    call.bridge.refused()
    await call.asked()
    await call.settle(0.2)
    assert call.bridge.confirmation.answering_bot == "kept"


# Results are not lost, and the call stays open.

@on_a_call
async def test_failed_update_is_said_again_once(call):
    await call.client(UPDATE)
    await call.reply(await call.asked(), fail=True)
    request = await call.asked()
    assert call.seen(request).count("Mochi") == 1
    await call.reply(request, fail=True)
    await call.silent()


@on_a_call
async def test_empty_update_is_said_again(call):
    await call.client(UPDATE)
    await call.reply(await call.asked())
    assert call.seen(await call.asked()).count("Mochi") == 1


@pytest.mark.parametrize("generated", [False, True])
def test_update_cut_off_at_its_start_is_said_again(generated):
    @on_a_call
    async def scenario(call):
        await call.client(UPDATE)
        await call.reply(await call.asked(), "There are 11 boxes.", seconds=2, end=generated)
        await call.user("What's the weather?")
        await call.reply(await call.asked("weather"), "Sunny.")
        assert call.seen(await call.asked("Mochi")).count("Mochi") == 1
    scenario()


@on_a_call
async def test_result_survives_its_reply_failing(call):
    await call.user("Check the weather.")
    request = await call.asked()
    await call.reply(request, "Let me check.", call=("c1", WEATHER), end=False)
    await call.tool("c1", "Sunny")
    await call.reply(request, fail=True)
    await call.asked("Sunny")


@on_a_call
async def test_result_survives_the_reply_about_it_failing(call):
    await call.user("Check the weather.")
    await call.reply(await call.asked(), "Let me check.", call=("c1", WEATHER))
    await call.tool("c1", "Sunny")
    await call.reply(await call.asked("Sunny"), fail=True)
    await call.reply(await call.asked("An earlier request came back"), "It's sunny.")
    await call.silent()


@on_a_call
async def test_result_after_a_failed_reply_is_spoken_and_blocks_nothing(call):
    await call.user("Check the weather.")
    request = await call.asked()
    await call.reply(request, "Let me check.", call=("c1", WEATHER), end=False)
    await call.reply(request, fail=True)
    await call.user("Check the weather.")
    await call.reply(await call.asked(), "Let me check.", call=("c2", WEATHER))
    await call.tool("c2", "Cloudy")
    await call.reply(await call.asked("Cloudy"), "It's cloudy.")
    await call.tool("c1", "Sunny")
    await call.asked("Sunny")


@on_a_call
async def test_failure_while_a_request_is_held_keeps_the_call(call):
    await call.user("Pay Rahul fifteen thousand.")
    request = await call.asked()
    await call.reply(request, call=("pay", PAY), end=False)
    await call.reply(request, fail=True)
    assert call.bridge.confirmation.held is None


@pytest.mark.parametrize("arguments", ['{"request": "Che', "[]"])
def test_unreadable_request_keeps_the_call_and_is_not_repeated_forever(arguments):
    @on_a_call
    async def scenario(call):
        await call.user("Check the weather.")
        await call.reply(await call.asked(), call=("c1", arguments))
        await call.reply(await call.asked("unreadable"), call=("c2", arguments))
        await call.silent()
        assert call.sent_requests() == []
    scenario()


def test_reads_the_voice_asked_for():
    setup = {"generationConfig": {"speechConfig": {"voiceConfig": {"prebuiltVoiceConfig": {"voiceName": " M02 "}}}}}
    assert gemini_live.GeminiSession(None, setup).voice == "m02"
    assert gemini_live.GeminiSession(None, {}).voice is None
