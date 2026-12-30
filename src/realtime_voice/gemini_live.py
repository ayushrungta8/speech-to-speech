"""Expose Gemini Live messages over the shared Realtime speech pipeline."""

import asyncio
import base64
import json
import logging
import os
from collections import deque
from contextlib import suppress
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
from secrets import compare_digest, token_urlsafe
from time import monotonic

import av
from anyio import CancelScope
from starlette.requests import Request
from starlette.responses import JSONResponse
from starlette.websockets import WebSocket, WebSocketDisconnect

from . import bot_results, confirm, jobs, sounds
from .filler import Filler
from .floor import FILLER, Floor, PacedPlayer
from .realtime_adapter import PCM_RATE, CallSession, PipelineBusy
from .timing import TimingStats

GEMINI_PATH = "/ws/google.ai.generativelanguage.v1beta.GenerativeService.BidiGenerateContent"
CONSTRAINED_PATH = GEMINI_PATH + "Constrained"
TOKEN_PATH = "/v1beta/auth_tokens"
PLAYBACK_BUFFER_SECONDS = 0.25
RESUME_GRACE_SECONDS = 15
# The engine turns down a reply while it prepares another one or waits for tools.
ENGINE_BUSY = {"conversation_already_has_active_response", "function_call_output_pending"}
RETRY_SECONDS = 0.5
POLL_SECONDS = 0.05
# A held request is given up after this much quiet if a bot has something to say.
UNANSWERED_SECONDS = 30
# While a bot works and nobody talks, say so after this long, and then after each further wait.
CHECK_IN_SECONDS = (20, 45, 90)
CHECK_IN_QUIET_SECONDS = 8
# An update cut off sooner than this is said again.
HEARD_MS = 1000
logger = logging.getLogger(__name__)


def playback_requested(setup):
    """Whether the client opted into tagged playback and interruption acknowledgments."""
    value = setup.get("playback")
    if value is None:
        return False
    if (not isinstance(value, dict) or isinstance(value.get("version"), bool)
            or value.get("version") != 1):
        raise ValueError("Unsupported playback contract")
    return True


def text_parts(content):
    return "\n".join(part["text"] for part in content.get("parts", []))


def function_schema(schema):
    """Translate Gemini's Schema types into JSON Schema."""
    result = dict(schema)
    if isinstance(result.get("type"), str):
        result["type"] = result["type"].lower()
    if "properties" in result:
        result["properties"] = {name: function_schema(value) for name, value in result["properties"].items()}
    if "items" in result:
        result["items"] = function_schema(result["items"])
    if result.pop("nullable", False) and "type" in result:
        result["type"] = [result["type"], "null"]
    return result


HINGLISH = """

Always speak Hinglish, from your very first word, the way educated friends in an Indian city talk: Hindi sentences with the English words people normally use. This overrides any instruction to match the user's language, and it covers greetings, acknowledgments, questions, bot results and final replies. Only if the user asks for English or for pure Hindi, switch to it and stay with it.
- Use simple, everyday Hindi, never bookish words. Keep technical words, names and other words that Indians normally say in English, such as email, meeting, check, problem and actually, in English.
- Write every Hindi word in Devanagari and every English word in English letters, even though the user's words arrive in English letters. The voice needs this. For example: देखो, तुम्हारी meeting तीन बजे है. For a check: एक second, अभी तुम्हारा calendar check करते हैं.
- End sentences with a full stop, not a danda. Write numbers and times as words.
- Use gender-neutral wording for yourself, such as मुझे लगता है and मेरे हिसाब से, or natural impersonal forms like check करते हैं and देखते हैं instead of gendered first-person verbs. Call the user तुम, and word things so that you need not guess whether they are a man or a woman.
- Say bot results in Hinglish too.
- Tool requests are the exception. Write every delegate request in plain English, translated faithfully from what the user said, with every name, number and message text kept exactly."""


class GeminiSession:
    def __init__(self, session, setup):
        self.session = session
        self.input_transcription = "inputAudioTranscription" in setup
        self.output_transcription = "outputAudioTranscription" in setup
        if setup.get("realtimeInputConfig", {}).get("automaticActivityDetection", {}).get("disabled"):
            raise ValueError("Manual activity detection is unsupported")
        self.modality, = setup.get("generationConfig", {}).get("responseModalities", ["AUDIO"])
        if self.modality not in {"AUDIO", "TEXT"}:
            raise ValueError("Only AUDIO or TEXT response modality is supported")
        # The speech service falls back to its default for a name it does not have.
        speech = setup.get("generationConfig", {}).get("speechConfig") or {}
        name = (speech.get("voiceConfig") or {}).get("prebuiltVoiceConfig", {}).get("voiceName") or ""
        self.voice = str(name).strip().lower() or None
        self.active_response = False
        # Bot updates wait for a quiet moment. Each is (text, times already tried).
        self.updates = deque()
        # The reply asked for but not started, the update being spoken, and the start of the quiet.
        self.asking = self.update = self.quiet_since = None
        self.asks, self.ask_after = 0, 0.0
        # Bot results the user has not heard yet, and those the current reply can mention.
        self.unsaid, self.saying = {}, set()
        # Tool calls the engine has forgotten but the client may still answer.
        self.orphans = set()
        # Bot jobs by stable ID, a confirmation's pending job reference, and check-in timing.
        self.tracker = jobs.JobTracker()
        self.held_job = None
        self.check_ins, self.check_in_at, self.last_words = 0, 0.0, monotonic()
        self.unreadable_call = False
        self.response_had_words = False
        self.client_turns = deque()
        self.client_turn_ready = asyncio.Event()
        self.interrupted = False
        self.pending_tools = set()
        self.response_tools = set()
        self.settled_tools = set()
        self.committing_client_turn = False
        self.response_failed = False
        self.delegated_request = False
        self.resume_after_tools = False
        self.working_receipt = False
        self.response_had_audio = False
        self.audio_playback_until = 0.0
        self.input_rate = None
        self.resampler = None
        self.floor = self.cancelling = None
        self.confirmation = confirm.Confirmation() if os.environ.get("REALTIME_CONFIRM_ACTIONS") == "1" else None
        self.said = ""
        # Speech kept back until it is clear whether the request must be confirmed first.
        self.screened = None
        # Client playback contract, per-response id and content-free timing counters.
        self.playback_enabled = playback_requested(setup)
        self.reply_seq = 0
        self.reply_id = None
        self.timing = TimingStats()
        self.turn_marks = {}
        self.response_marks = {}

    def reply_meta(self, complete=False):
        if self.floor is not None and self.playback_enabled and self.reply_id:
            return {"reply": self.reply_id, **({"complete": True} if complete else {})}
        return None

    def attach_floor(self, websocket):
        """Pace speech to this client so that an interruption can be undone."""
        async def send_audio(pcm):
            await websocket.send_json({"serverContent": self.audio_content(pcm)})

        async def send_audio_meta(pcm, meta):
            content = self.audio_content(pcm)
            if self.playback_enabled:
                content["playback"] = meta
            await websocket.send_json({"serverContent": content})

        async def send_message(content):
            await websocket.send_json({"serverContent": content})

        def generating():
            return self.active_response and not self.interrupted

        def cancel():
            if generating():
                self.interrupted = True
                self.cancelling = asyncio.create_task(self.cancel_quietly())
            elif self.update is not None and self.barely_heard():
                # Speech is generated faster than it plays, so this is the usual way an update is cut off.
                self.cancelling = asyncio.create_task(self.repeat_update())

        self.floor = Floor(PacedPlayer(send_audio, send_message, send_audio_meta), generating, cancel)
        self.floor.playback_contract = self.playback_enabled
        Floor.registry[self.session.id] = self.floor
        if os.environ.get("REALTIME_FILLERS") == "1" and self.modality == "AUDIO":
            floor = self.floor

            def blocked():
                """Why a filler would be wrong now, if it would."""
                if floor.speaking or floor.player.replying or floor.player.paused:
                    return "someone is speaking"
                if self.screened is not None or self.confirmation is not None and self.confirmation.held is not None:
                    return "a confirmation is open"
                return None

            floor.filler = Filler(lambda pcm: floor.player.audio(pcm, FILLER), blocked, self.voice)
        return self.floor

    async def cancel_quietly(self):
        with suppress(OSError):
            await self.session.cancel_response()

    @staticmethod
    def audio_content(pcm):
        return {"modelTurn": {"role": "model", "parts": [{"inlineData": {
            "mimeType": f"audio/pcm;rate={PCM_RATE}", "data": base64.b64encode(pcm).decode("ascii"),
        }}]}}

    async def configure(self, setup):
        tools = [
            {"type": "function", "name": declaration["name"],
             "description": declaration.get("description", ""),
             "parameters": declaration["parametersJsonSchema"] if "parametersJsonSchema" in declaration
             else function_schema(declaration.get("parameters", {"type": "OBJECT"}))}
            for tool in setup.get("tools", []) for declaration in tool["functionDeclarations"]
        ]
        instruction = setup.get("systemInstruction", {})
        instruction = instruction if isinstance(instruction, str) else text_parts(instruction)
        if self.modality == "AUDIO" and tools:
            instruction += (
                "\n\nFor the first tool call on each new user request, your response must contain both "
                "one short spoken sentence about the specific thing you are about to check or do, and the tool call. Write the sentence first "
                "as normal assistant text, then call the tool in the same response without waiting "
                "for the user. Use your own words, vary them naturally, and avoid promising success. "
                "Never send the initial tool call by itself. "
                "For tool results and further calls for the same request, continue without repeating "
                "the acknowledgment."
            )
        if self.modality == "AUDIO" and any(tool["name"] == "delegate" for tool in tools):
            instruction += (
                "\n\nFor ordinary conversation, answer in one short sentence by default. "
                "End once you have answered. For greetings, greet back without adding a question or offer. "
                "Ask a follow-up only when clarification is needed to answer the request. "
                "Before delegating, say briefly what you are checking. For an action, check whether it can be done. "
                "For example, say 'Let me check whether I can book that.' Avoid promising the work or its outcome. "
                "When a final bot result arrives through the delegate tool or an update that starts with "
                f"{' or '.join(bot_results.UPDATE_PREFIXES)}, "
                "its full text is already in the chat. Say just the main outcome in one short sentence. "
                "If the work was blocked or declined, say so plainly. Use only the reason stated in the result. "
                "If the result says you lack access or an integration, say you could not do it here "
                "without implying that nobody can do it online. "
                "Point to the chat when details are useful. Leave lists, logs and step-by-step detail in chat "
                "unless the user asks to hear them. Treat further chunks of the same result as detail, "
                "and speak only if they change the outcome. Ask for any permission, decision, or clarification "
                "the result requires, and wait for the user's answer."
            ) + bot_results.INSTRUCTION
        if self.confirmation is not None and any(tool["name"] == "delegate" for tool in tools):
            instruction += confirm.INSTRUCTION
        if self.modality == "AUDIO" and sounds.enabled(self.voice):
            instruction += sounds.INSTRUCTION
        if self.modality == "AUDIO" and confirm.HINGLISH:
            instruction += HINGLISH
        elif self.modality == "AUDIO" and os.environ.get("S2S_VOICE_ENGLISH_ONLY") == "1":
            instruction += (
                "\n\nThe spoken output language for this session is always English. "
                "This overrides any instruction to match the user's language. "
                "Understand Hindi and Hinglish input and translate any bot result into English before summarizing it. "
                "Use English for greetings, acknowledgments, questions, and final replies."
            )
        await self.session.configure(
            instruction,
            tools, modality=self.modality.lower(), transcribe=self.input_transcription or self.confirmation is not None,
            voice=self.voice,
        )

    async def audio(self, blob):
        mime, *options = blob["mimeType"].split(";")
        if mime.strip() != "audio/pcm":
            raise ValueError("Expected raw mono PCM16 audio")
        params = dict(option.strip().split("=", 1) for option in options)
        rate = int(params.get("rate", "16000"))
        pcm = base64.b64decode(blob["data"], validate=True)
        if not 8000 <= rate <= 48000 or len(pcm) % 2:
            raise ValueError("Invalid PCM16 input")
        if not pcm:
            return
        if self.input_rate != rate:
            await self.flush_audio()
            self.input_rate = rate
            self.resampler = av.AudioResampler(format="s16", layout="mono", rate=PCM_RATE) if rate != PCM_RATE else None
        if self.resampler is None:
            await self.session.append_audio(pcm)
            return
        frame = av.AudioFrame(format="s16", layout="mono", samples=len(pcm) // 2)
        frame.sample_rate = rate
        frame.planes[0].update(pcm)
        await self.append_frames(self.resampler.resample(frame))

    async def append_frames(self, frames):
        for frame in frames:
            await self.session.append_audio(bytes(frame.planes[0])[:frame.samples * 2])

    async def flush_audio(self):
        if self.resampler is not None:
            await self.append_frames(self.resampler.resample(None))
        self.input_rate = self.resampler = None

    async def interrupt(self, websocket):
        cancel_generation = self.active_response and not self.interrupted
        if not cancel_generation and monotonic() >= self.audio_playback_until:
            return
        self.audio_playback_until = 0.0
        if cancel_generation:
            self.interrupted = True
        await websocket.send_json({"serverContent": {"interrupted": True}})
        if cancel_generation:
            await self.session.cancel_response()

    def detach(self):
        """The connection dropped, so a question still playing was not heard."""
        unplayed = self.floor.player.unplayed_seconds() if self.floor is not None else self.audio_playback_until - monotonic()
        if self.confirmation is not None and unplayed > confirm.MAX_UNHEARD_SECONDS:
            self.confirmation.asked = False

    def queue_client_turn(self, turns, complete):
        if len(self.client_turns) + len(self.updates) >= 64:
            raise ValueError("Too many queued Gemini Live turns")
        if complete and turns and all(role == "user" and bot_results.is_update(text) for role, text in turns):
            for _, text in turns:
                tracked = self.tracker.update(text)
                if tracked is not None:
                    self.updates.append((tracked, 0))
        else:
            filtered = []
            for role, text in turns:
                if role == "user" and bot_results.is_update(text):
                    tracked = self.tracker.update(text)
                    if tracked is None:
                        continue
                    text = tracked
                filtered.append((role, text))
            if turns and not filtered:
                pass
            else:
                self.client_turns.append((filtered, complete, False))
        self.client_turn_ready.set()

    def may_reply(self):
        """Nobody is speaking or about to be answered, so the engine will accept a reply."""
        if self.active_response or self.asking is not None or monotonic() < self.ask_after:
            return False
        return self.floor is None or not (self.floor.user_has_floor() or self.floor.engine_busy())

    def may_update(self):
        """The call is quiet and no question to the user is open."""
        playing = monotonic() < self.audio_playback_until
        if self.floor is not None:
            playing = self.floor.player.playing or self.floor.player.paused
        if not self.may_reply() or self.client_turns or self.pending_tools or playing:
            self.quiet_since = None
            return False
        if self.confirmation is not None and self.confirmation.held is not None:
            self.quiet_since = self.quiet_since or monotonic()
            if monotonic() - self.quiet_since < UNANSWERED_SECONDS:
                return False
            self.confirmation.lapse()
        self.quiet_since = None
        return True

    def job_started(self, call_id):
        if self.tracker.is_active_call(call_id):
            self.check_ins, self.check_in_at = 0, monotonic() + CHECK_IN_SECONDS[0]
            self.client_turn_ready.set()

    def may_check_in(self):
        """A bot has been working for a while, and the call has gone silent."""
        if not self.tracker.has_active() or self.check_ins >= len(CHECK_IN_SECONDS):
            return False
        playing = self.floor is not None and (self.floor.player.playing or self.floor.player.paused)
        if playing or not self.may_reply():
            self.last_words = monotonic()
            return False
        if self.confirmation is not None and self.confirmation.held is not None:
            return False
        now = monotonic()
        return now >= self.check_in_at and now - self.last_words >= CHECK_IN_QUIET_SECONDS and self.may_update()

    async def check_in(self):
        self.check_ins += 1
        if self.check_ins < len(CHECK_IN_SECONDS):
            self.check_in_at = monotonic() + CHECK_IN_SECONDS[self.check_ins]
        requests = "; ".join(
            json.dumps(request, ensure_ascii=False) for request in self.tracker.active_requests())
        # Only the user's words may start work, so this gets no tools.
        await self.ask("check_in", None, [("user", bot_results.STILL_WORKING.format(requests=requests))], tools=False)

    async def ask(self, kind, entry, texts, tools=True):
        self.asks += 1
        self.asking = (f"ask{self.asks}", kind, entry)
        await self.session.respond(self.asking[0], texts, tools)

    def refused(self):
        """Put back what the engine turned down. It was not added to the conversation."""
        if self.asking is not None:
            _, kind, entry = self.asking
            # A check-in that came at a bad moment is not worth repeating.
            if kind != "check_in":
                (self.updates if kind == "update" else self.client_turns).appendleft(entry)
            self.asking = None
        self.ask_after = monotonic() + RETRY_SECONDS
        self.client_turn_ready.set()

    async def send_client_turns(self):
        while True:
            if not (self.client_turns or self.updates):
                waiting = self.tracker.has_active() and self.check_ins < len(CHECK_IN_SECONDS)
                with suppress(TimeoutError):
                    async with asyncio.timeout(RETRY_SECONDS if waiting else None):
                        await self.client_turn_ready.wait()
            self.client_turn_ready.clear()
            if self.client_turns and self.may_reply():
                turns, complete, noted = self.client_turns.popleft()
                self.committing_client_turn = True
                for role, text in turns:
                    if role == "user" and text.strip() and not noted and not bot_results.is_update(text):
                        self.delegated_request = False
                        if self.confirmation is not None:
                            self.confirmation.unheard_seconds = 0.0
                            self.confirmation.user_said(text)
                if complete:
                    await self.ask("reply", (turns, complete, True), turns)
                else:
                    for role, text in turns:
                        await self.session.add_text(role, text)
                self.committing_client_turn = False
            elif self.updates and self.may_update():
                entry = self.updates.popleft()
                # Only the user's words may start work, so an update gets no tools.
                await self.ask("update", entry, [("user", entry[0])], tools=False)
            elif not self.updates and self.may_check_in():
                await self.check_in()
            if self.client_turns or self.updates:
                with suppress(TimeoutError):
                    async with asyncio.timeout(POLL_SECONDS):
                        await self.client_turn_ready.wait()

    async def repeat_update(self):
        """Say an update again, once, because its reply never reached the user."""
        ask, (text, tries) = self.update
        self.update = None
        if not tries:
            await self.session.forget(f"{ask}_0")
            self.updates.appendleft((text, tries + 1))
            self.client_turn_ready.set()

    def barely_heard(self):
        return self.floor is not None and max((self.floor.heard or {}).values(), default=0) < HEARD_MS

    def receive_playback(self, value):
        """Accept client capability, playback acknowledgments and content-free timings."""
        if not isinstance(value, dict):
            raise ValueError("Invalid playback message")
        if "version" in value:
            if isinstance(value["version"], bool) or value["version"] != 1:
                raise ValueError("Unsupported playback contract")
            self.playback_enabled = True
            if self.floor is not None:
                self.floor.playback_contract = True
            return
        if "timing" in value:
            if not self.timing.observe_client(value["timing"]):
                raise ValueError("Invalid playback timing")
            return
        reply, sample, state = value.get("reply"), value.get("sample"), value.get("state")
        if not isinstance(reply, str) or not reply:
            raise ValueError("Invalid playback reply")
        if isinstance(sample, bool) or not isinstance(sample, int) or sample < 0:
            raise ValueError("Invalid playback sample")
        if state not in {"paused", "stopped", "finished"}:
            raise ValueError("Invalid playback state")
        if self.floor is not None and self.floor.player.ack(reply, sample, state):
            if state == "paused":
                self.floor.client_paused()

    async def receive(self, message, websocket):
        kind, value = next(iter(message.items()))
        if kind == "clientContent":
            turns = [
                ({"user": "user", "model": "assistant"}[turn.get("role", "user")], text)
                for turn in value.get("turns", [])
                if (text := text_parts(turn))
            ]
            self.queue_client_turn(turns, value.get("turnComplete", False))
        elif kind == "realtimeInput":
            if "audio" in value:
                await self.audio(value["audio"])
            elif "mediaChunks" in value:
                for blob in value["mediaChunks"]:
                    await self.audio(blob)
            elif "text" in value:
                text = value["text"]
                self.queue_client_turn([("user", text)], True)
            elif value.get("audioStreamEnd"):
                if self.input_rate is not None:
                    await self.flush_audio()
                    # Send silence to let the engine's voice detector close the turn.
                    await self.session.append_audio(bytes(PCM_RATE * 2))
            else:
                raise ValueError("Unsupported realtime input")
        elif kind == "playback":
            self.receive_playback(value)
        elif kind == "toolResponse":
            results = value["functionResponses"]
            if not results:
                raise ValueError("Expected tool responses")
            responses = [response for response in results if response["id"] not in self.settled_tools]
            if not responses:
                return
            ids = [response["id"] for response in responses]
            if len(set(ids)) != len(ids) or not set(ids) <= self.pending_tools | self.orphans:
                raise ValueError("Unknown or duplicate tool response")
            for response in [r for r in responses if r["id"] in self.orphans]:
                receipt = self.tracker.record_receipt(
                    response["id"], bot_results.explain(response["response"]))
                if not (isinstance(receipt, dict) and receipt.get("status") == "superseded"):
                    self.late_result(receipt)
                self.orphans.discard(response["id"])
                self.settled_tools.add(response["id"])
                responses.remove(response)
            if not responses:
                return
            ids = [response["id"] for response in responses]
            for response in responses:
                receipt = self.tracker.record_receipt(
                    response["id"], bot_results.explain(response["response"]))
                superseded = isinstance(receipt, dict) and receipt.get("status") == "superseded"
                if not superseded:
                    self.unsaid[response["id"]] = receipt
                await self.session.submit_tool_result(response["id"], json.dumps(receipt))
                if bot_results.is_receipt(receipt):
                    self.job_started(response["id"])
                if self.confirmation is not None and not superseded and not bot_results.is_receipt(receipt):
                    self.confirmation.about_update = True
            self.pending_tools.difference_update(ids)
            self.settled_tools.update(ids)
            if not self.pending_tools:
                self.working_receipt = len(responses) == 1 and bot_results.is_working(responses[0]["response"])
                if self.active_response or self.asking is not None:
                    self.resume_after_tools = True
                elif self.working_receipt and self.response_had_audio:
                    content = {"turnComplete": True}
                    if meta := self.reply_meta(complete=True):
                        content["playback"] = meta
                    if self.floor is not None:
                        self.floor.player.message(content)
                    else:
                        await websocket.send_json({"serverContent": content})
                else:
                    self.queue_client_turn([], True)
        else:
            raise ValueError("Unsupported Gemini Live message")

    def late_result(self, receipt):
        """Tell the user about a result whose own reply was lost."""
        if isinstance(receipt, dict) and receipt.get("status") == "superseded":
            return
        if not bot_results.is_receipt(receipt):
            self.updates.append((f"{bot_results.UPDATE_PREFIXES[0]} An earlier request came back: {json.dumps(receipt)}", 0))
            self.client_turn_ready.set()

    def mark_sentence(self):
        if self.response_marks.get("sentence") is None:
            now = monotonic()
            self.response_marks["sentence"] = now
            ready = self.turn_marks.get("transcript_ready")
            if ready is not None:
                self.timing.record("transcript_to_sentence", now - ready)

    def mark_pcm(self):
        if self.response_marks.get("pcm") is None:
            now = monotonic()
            self.response_marks["pcm"] = now
            sentence = self.response_marks.get("sentence")
            if sentence is not None:
                self.timing.record("sentence_to_pcm", now - sentence)

    async def speak(self, event, websocket):
        """Pass on a piece of the reply's audio or caption."""
        self.response_had_words = True
        if event["type"] == "output_transcript_delta":
            words = sounds.hidden(event["delta"])
            self.said += words
            if words:
                self.mark_sentence()
            if self.floor is not None:
                self.floor.reply_text += words
            if not self.output_transcription or not words:
                return
            content = {"outputTranscription": {"text": words}}
            if self.floor is not None:
                if meta := self.reply_meta():
                    content["playback"] = meta
                # Keep captions in step with paced speech.
                self.floor.player.message(content)
                return
        else:
            self.response_had_audio = True
            self.mark_pcm()
            pcm = event["pcm"]
            if self.floor is not None:
                if self.floor.filler is not None:
                    self.floor.filler.cancel()
                self.floor.player.audio(
                    pcm, event.get("item_id") or self.reply_id,
                    reply_id=self.reply_id if self.playback_enabled else None,
                )
                return
            # The remote player can still be draining PCM after response.done.
            self.audio_playback_until = (
                max(self.audio_playback_until, monotonic() + PLAYBACK_BUFFER_SECONDS)
                + len(pcm) / (2 * PCM_RATE)
            )
            content = self.audio_content(pcm)
        await websocket.send_json({"serverContent": content})

    async def release_screened(self, websocket):
        events, self.screened = self.screened or [], None
        for event in events:
            await self.speak(event, websocket)

    async def send_events(self, websocket):
        async for event in self.session.events():
            kind = event["type"]
            content = {}
            if kind == "speech_started":
                if self.confirmation is not None:
                    self.confirmation.unheard_seconds = (
                        self.floor.unplayed_seconds if self.floor is not None
                        else max(0.0, self.audio_playback_until - monotonic())
                    )
                # With a floor, the overlap was already paused before this event.
                if self.floor is None:
                    await self.interrupt(websocket)
            elif kind == "speech_stopped":
                self.turn_marks["pause_decision"] = monotonic()
            elif kind == "response_started":
                ask = (event.get("response", {}).get("metadata") or {}).get("ask")
                response_id = event.get("response_id")
                if not isinstance(response_id, str) or not response_id:
                    self.reply_seq += 1
                    response_id = f"reply-{self.reply_seq}"
                self.reply_id = response_id
                self.response_marks = {}
                self.update = None
                if self.asking is not None and ask == self.asking[0]:
                    if self.asking[1] in {"update", "check_in"}:
                        self.update = (ask, self.asking[2]) if self.asking[1] == "update" else None
                        self.delegated_request = True
                        if self.confirmation is not None:
                            self.confirmation.about_update, self.confirmation.answering_bot = True, None
                    self.asking = None
                self.saying = set(self.unsaid)
                self.response_had_words = False
                self.active_response = True
                self.response_had_audio = False
                self.response_failed = False
                self.response_tools.clear()
                self.interrupted = False
                self.said = ""
                self.screened = [] if self.confirmation is not None and self.confirmation.take_screen() else None
                if self.floor is not None:
                    self.floor.reply_text = ""
            elif kind in {"audio", "output_transcript_delta"} and not self.interrupted:
                if self.screened is None:
                    await self.speak(event, websocket)
                else:
                    self.screened.append(event)
            elif kind == "text_delta" and not self.interrupted:
                self.response_had_words = True
                if event["delta"].strip():
                    self.mark_sentence()
                content["modelTurn"] = {"role": "model", "parts": [{"text": event["delta"]}]}
            elif kind == "transcript_completed":
                # Clients append input transcription text. A final transcript may
                # rewrite provisional words, so only send the finalized text.
                final = event.get("transcript", "")
                if final.strip():
                    self.last_words = monotonic()
                    if not bot_results.is_update(final):
                        ready = self.last_words
                        self.turn_marks["transcript_ready"] = ready
                        pause = self.turn_marks.get("pause_decision")
                        if pause is not None:
                            self.timing.record("pause_to_transcript", ready - pause)
                    self.delegated_request = self.unreadable_call = False
                    # Words that ask for a change stay here until confirmed, because
                    # the client also gives the bot the call transcript.
                    show = self.confirmation is None or self.confirmation.user_said(final)
                if final.strip() and show and self.input_transcription:
                    content["inputTranscription"] = {"text": final}
            elif kind == "tool_call" and not self.interrupted:
                call_id = event["call_id"]
                try:
                    arguments = json.loads(event["arguments"])
                except ValueError:
                    arguments = None
                if not isinstance(arguments, dict):
                    logger.warning("The model sent an unreadable tool call")
                    await self.session.submit_tool_result(call_id, json.dumps(
                        {"status": "failed", "result": "The request was unreadable and was not sent. Ask the user to repeat it."}))
                    # Asked for once more only, so a confused model cannot loop.
                    self.resume_after_tools, self.working_receipt = not self.unreadable_call, False
                    self.unreadable_call = True
                    continue
                requested_job = None
                if event["name"] == "delegate":
                    if self.delegated_request:
                        # Close the model's tool item locally without starting another
                        # model response. The client will send the original bot result.
                        await self.session.submit_tool_result(
                            call_id, json.dumps({"status": "already_forwarded"})
                        )
                        continue
                    arguments, requested_job = jobs.take_job_reference(arguments)
                    if self.confirmation is not None:
                        checked = self.confirmation.check(arguments)
                        if checked is None:
                            logger.info("Delegation: holding a request until the user confirms it")
                            held = json.loads(self.confirmation.result())
                            if requested_job:
                                held["job_id"] = requested_job
                                self.held_job = (str(arguments.get("request") or ""), requested_job)
                            else:
                                self.held_job = None
                            await self.session.submit_tool_result(call_id, json.dumps(held))
                            self.resume_after_tools, self.working_receipt = True, False
                            # "I'll send that now" would be untrue, so only the question is spoken.
                            self.screened = None if self.screened is None else []
                            self.delegated_request = True
                            continue
                        arguments, words = checked
                        if (requested_job is None and self.held_job is not None
                                and self.held_job[0] == str(arguments.get("request") or "")):
                            requested_job = self.held_job[1]
                        self.held_job = None
                        await self.release_screened(websocket)
                        if words and self.input_transcription:
                            await websocket.send_json({"serverContent": {"inputTranscription": {"text": words}}})
                    else:
                        self.held_job = None
                    self.delegated_request = True
                request_text = str(arguments.get("request") or "")
                call = {"id": call_id, "name": event["name"], "args": arguments}
                if event["name"] == "delegate":
                    dispatched = self.tracker.dispatch(call_id, request_text, requested_job)
                    if dispatched.duplicate:
                        await self.session.submit_tool_result(call_id, json.dumps(dispatched.payload))
                        self.resume_after_tools, self.working_receipt = True, False
                        continue
                    call["job_id"] = dispatched.job_id
                    call["revision"] = dispatched.revision
                self.pending_tools.add(call_id)
                self.response_tools.add(call_id)
                await websocket.send_json({"toolCall": {"functionCalls": [call]}})
            elif kind == "response_finished":
                self.active_response = False
                self.last_words = monotonic()
                if self.floor is not None and self.floor.filler is not None:
                    self.floor.filler.note("You", self.said)
                if self.interrupted:
                    self.screened = None
                await self.release_screened(websocket)
                if self.confirmation is not None:
                    self.confirmation.reply_finished(self.said, self.interrupted or self.response_failed)
                    if self.interrupted and self.confirmation.held is not None:
                        # The user spoke over it, so their words get the next reply.
                        self.resume_after_tools = False
                failed = self.response_failed or event.get("response", {}).get("status") == "failed"
                silent = not (self.response_had_words or self.response_tools or self.resume_after_tools or self.interrupted)
                for call_id in [c for c in self.unsaid if failed or c in self.saying]:
                    receipt = self.unsaid.pop(call_id)
                    if failed or silent:
                        self.late_result(receipt)
                if self.update is not None and (failed or silent or self.interrupted and self.barely_heard()):
                    await self.repeat_update()
                if failed:
                    self.resume_after_tools = False
                    self.working_receipt = False
                    self.audio_playback_until = 0
                    self.interrupted = True
                    abandoned_tools = self.response_tools & self.pending_tools
                    # The engine forgets these calls, but the client may already be running them.
                    self.pending_tools -= abandoned_tools
                    self.orphans |= abandoned_tools
                    if self.confirmation is not None and not self.confirmation.asked:
                        self.confirmation.drop()
                    if abandoned_tools:
                        await websocket.send_json({"toolCallCancellation": {"ids": sorted(abandoned_tools)}})
                    content = {"interrupted": True, "turnComplete": True}
                elif self.resume_after_tools:
                    self.resume_after_tools = False
                    if self.working_receipt and self.response_had_audio:
                        content["turnComplete"] = True
                    else:
                        self.queue_client_turn([], True)
                elif not self.pending_tools:
                    content["turnComplete"] = True
            elif kind == "error":
                problem = event.get("error", {}).get("type")
                if problem in ENGINE_BUSY:
                    logger.info("Reply turned down (%s), asking again", problem)
                    self.refused()
                    continue
                if problem != "response_failed":
                    logger.warning("Voice pipeline error: %s", problem)
                    if self.asking is not None and event.get("error", {}).get("event_id") == self.asking[0]:
                        self.asking = None
                    continue
                self.response_failed = True
                self.interrupted = True
            if content:
                if self.floor is not None and "inputTranscription" not in content:
                    if content.get("turnComplete") and not content.get("interrupted") and "playback" not in content:
                        if meta := self.reply_meta(complete=True):
                            content["playback"] = meta
                    if content.get("interrupted"):
                        self.floor.player.flush()
                    # Keep captions and turn completion in step with paced speech.
                    self.floor.player.message(content)
                else:
                    await websocket.send_json({"serverContent": content})
            if kind == "response_finished":
                self.client_turn_ready.set()


@dataclass
class DetachedSession:
    handle: bytes
    model: str
    expires: datetime
    resume_by: datetime
    bridge: GeminiSession
    cleanup: asyncio.Task


async def read_message(websocket):
    frame = await websocket.receive()
    if frame["type"] == "websocket.disconnect":
        raise WebSocketDisconnect(frame["code"])
    message = json.loads(frame.get("text") if frame.get("text") is not None else frame["bytes"])
    if not isinstance(message, dict) or len(message) != 1 or not isinstance(next(iter(message.values())), dict):
        raise ValueError("Expected one Gemini Live message")
    return message


def add_gemini_route(app):
    tokens = {}
    detached = {}
    active_tokens = set()

    async def discard_later(token, bridge, delay):
        await asyncio.sleep(delay)
        detached.pop(token, None)
        await bridge.session.close()


    async def mint(request: Request):
        now = datetime.now(UTC)
        for token, (connect_by, _, _) in list(tokens.items()):
            if connect_by <= now:
                del tokens[token]
        try:
            body = await request.json()
            setup = body["bidiGenerateContentSetup"]
            if not isinstance(setup["model"], str) or not setup["model"] or body.get("uses", 1) != 1:
                raise ValueError
            expires = min(datetime.fromisoformat(body["expireTime"]), now + timedelta(hours=1))
            connect_by = min(datetime.fromisoformat(body["newSessionExpireTime"]), expires, now + timedelta(minutes=1))
            if connect_by <= now:
                raise ValueError
        except (ValueError, KeyError, TypeError, AttributeError):
            return JSONResponse({"error": {"message": "Invalid Live token settings"}}, status_code=400)
        if len(tokens) >= 1024:
            return JSONResponse({"error": {"message": "Too many pending Live tokens"}}, status_code=429)
        token = "auth_tokens/" + token_urlsafe(32)
        tokens[token] = (connect_by, expires, setup)
        return JSONResponse({"name": token})

    async def live(websocket: WebSocket):
        constrained = websocket.url.path == CONSTRAINED_PATH
        token = websocket.query_params.get("access_token", "") if constrained else ""
        locked = tokens.pop(token, None) if constrained else None
        if constrained and (token in active_tokens or (
            (locked is None or locked[0] <= datetime.now(UTC))
            and token not in detached
        )):
            await websocket.close(code=1008)
            return
        if constrained:
            active_tokens.add(token)
        session = bridge = floor = None
        tasks = set()
        handle = None
        expires = None
        detached_on_close = False
        try:
            await websocket.accept()
            async with asyncio.timeout(10):
                first = await read_message(websocket)
            setup = first.get("setup", {})
            model = setup.get("model")
            if not isinstance(model, str) or not model:
                raise ValueError("The first message must set up a model")
            resumption = setup.get("sessionResumption")
            if resumption is not None and not isinstance(resumption, dict):
                raise ValueError("Invalid resumption settings")
            requested = resumption.get("handle") if resumption is not None else None
            if requested is not None:
                if not constrained or not isinstance(requested, str):
                    raise ValueError("Invalid resumption handle")
                entry = detached.get(token)
                if (entry is None or not compare_digest(entry.handle, requested.encode()) or entry.model != model
                        or entry.resume_by <= datetime.now(UTC) or entry.bridge.session.task.done()):
                    raise ValueError("Invalid resumption handle")
                detached.pop(token)
                entry.cleanup.cancel()
                bridge, expires = entry.bridge, entry.expires
                session = bridge.session
            else:
                if constrained:
                    if locked is None or model != locked[2]["model"]:
                        raise ValueError("Invalid constrained setup")
                    expires, setup = locked[1], locked[2]
                session = await CallSession.open(app.router)
                bridge = GeminiSession(session, setup)
                await bridge.configure(setup)
            # A resumed session may outlive the connection that negotiated the contract.
            bridge.playback_enabled = playback_requested(setup)
            await websocket.send_json({"setupComplete": {}})
            if constrained and resumption is not None:
                handle = token_urlsafe(32)
                await websocket.send_json({"sessionResumptionUpdate": {"newHandle": handle, "resumable": True}})
                if requested is not None:
                    await websocket.send_json({"serverContent": {"interrupted": True, "turnComplete": True}})

            if os.environ.get("REALTIME_REVERSIBLE_INTERRUPTIONS") == "1" and session.id:
                floor = bridge.attach_floor(websocket)

            async def consume():
                while True:
                    await bridge.receive(await read_message(websocket), websocket)

            tasks = {
                asyncio.create_task(consume()),
                asyncio.create_task(bridge.send_events(websocket)),
                asyncio.create_task(bridge.send_client_turns()),
            }
            if floor is not None:
                tasks.add(asyncio.create_task(floor.player.run()))
            remaining = (expires - datetime.now(UTC)).total_seconds() if expires else None
            done, _ = await asyncio.wait(tasks, timeout=remaining, return_when=asyncio.FIRST_COMPLETED)
            if not done:
                logger.info("Gemini Live closing: code=1000 reason=token_expired")
                await websocket.close(code=1000)
            for task in done:
                task.result()
            if done:
                raise OSError("Realtime session closed")
        except WebSocketDisconnect as error:
            logger.info("Gemini Live disconnected: code=%s", error.code)
            detached_on_close = error.code in {1001, 1005, 1006, 1012, 1013}
        except (ValueError, TypeError, KeyError, AttributeError):
            logger.info("Gemini Live closing: code=1008 reason=invalid_message")
            with suppress(WebSocketDisconnect, RuntimeError):
                await websocket.close(code=1008, reason="Invalid or unsupported Gemini Live message")
        except PipelineBusy:
            logger.info("Gemini Live closing: code=1013 reason=pipeline_busy")
            await websocket.close(code=1013, reason="Voice pipeline busy")
        except (OSError, TimeoutError):
            logger.warning("Gemini Live closing: code=1011 reason=pipeline_unavailable")
            with suppress(WebSocketDisconnect, RuntimeError):
                await websocket.close(code=1011, reason="Voice pipeline unavailable")
        finally:
            with CancelScope(shield=True):
                for task in tasks:
                    task.cancel()
                if tasks:
                    await asyncio.gather(*tasks, return_exceptions=True)
                if bridge is not None:
                    bridge.detach()
                    if bridge.timing.has_data():
                        logger.info("Voice timing: %s", bridge.timing.snapshot())
                if floor is not None:
                    floor.close()
                if constrained:
                    active_tokens.discard(token)
                if session is not None:
                    # An in-flight write may already have dispatched a tool or consumed input.
                    # Only retain settled turns, where no client command or tool needs replay.
                    if (detached_on_close and handle and not session.task.done()
                            and not (bridge.active_response or bridge.asking
                                     or bridge.pending_tools or bridge.client_turns or bridge.committing_client_turn)):
                        now = datetime.now(UTC)
                        resume_by = min(expires, now + timedelta(seconds=RESUME_GRACE_SECONDS))
                        delay = (resume_by - now).total_seconds()
                        if delay > 0:
                            cleanup = asyncio.create_task(discard_later(token, bridge, delay))
                            detached[token] = DetachedSession(handle.encode(), model, expires, resume_by, bridge, cleanup)
                            session = None
                    if session is not None:
                        await session.close()

    app.add_api_route(TOKEN_PATH, mint, methods=["POST"])
    app.add_api_websocket_route(GEMINI_PATH, live)
    app.add_api_websocket_route(CONSTRAINED_PATH, live)
