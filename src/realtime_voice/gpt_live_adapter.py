"""Map GPT-Live calls and delegations onto the shared voice session."""

import asyncio
import json
from functools import partial

import httpx
from aiortc import RTCSessionDescription

from . import gpt_live_webrtc
from .realtime_adapter import CallSession


class GPTLiveCall(gpt_live_webrtc.LiveCall):
    async def begin(self, offer):
        self.response_idle = asyncio.Event()
        self.response_idle.set()
        self.transcript = None
        self.active_tools = set()
        self.acknowledgments = {}
        self.response_id = None
        self.interrupted_response = None
        self.audio_start = None
        self.audio_samples = 0
        instructions = offer.session.instructions + (
            "\nCall delegate for requests that require the OpenMaus bot. Call it at most once per caller turn. "
            "When answering from context, keep the answer short. Never promise to check something without calling delegate. "
            "When delegating, put one natural sentence specific to the caller's request in the tool acknowledgment. "
            "The caller will hear that sentence verbatim once the handoff starts."
        )
        tools = [{"type": "function", "name": "delegate",
                  "description": "Ask the OpenMaus bot to act on the caller's latest request.",
                  "parameters": {"type": "object", "properties": {
                      "acknowledgment": {"type": "string", "description": "One brief spoken line about this request."},
                  }, "required": ["acknowledgment"], "additionalProperties": False}}]
        await self.session.configure(instructions, tools, offer.session.input)
        await self.peer.setRemoteDescription(RTCSessionDescription(sdp=offer.transport.sdp, type="offer"))
        await self.peer.setLocalDescription(await self.peer.createAnswer())
        self.background(self.read_session())
        self.background(self.read_announcements())
        self.background(self.watch_connection())
        return self.peer.localDescription.sdp

    async def respond(self, instructions):
        await self.response_idle.wait()
        self.response_idle.clear()
        await self.session.speak(instructions)

    async def confirm_caller_speech(self, item_id, text, *, partial):
        if item_id != self.active_input or item_id in self.confirmed_inputs:
            return
        if not gpt_live_webrtc.contains_spoken_word(text):
            return
        self.confirm_speech(item_id, text, partial=partial)
        if self.interrupted_response and self.interrupted_response == self.response_id:
            await self.session.cancel_response()

    async def acknowledge(self, generation, text):
        await self.response_idle.wait()
        if generation != self.speech_generation or self.audio_samples or not text:
            return
        if not self.acknowledgment_speech:
            return
        url, key, model, voice, rate = self.acknowledgment_speech
        try:
            async with httpx.AsyncClient(timeout=5) as client:
                reply = await client.post(
                    url, headers={"Authorization": "Bearer " + key} if key else {},
                    json={"model": model, "voice": voice, "input": text, "response_format": "pcm"},
                )
                reply.raise_for_status()
        except (httpx.HTTPError, OSError) as error:
            gpt_live_webrtc.LOG.warning("Handoff acknowledgment failed (%s)", type(error).__name__)
            return
        pcm = reply.content
        if pcm and rate != gpt_live_webrtc.RATE:
            import numpy as np
            import soxr

            samples = np.frombuffer(pcm, dtype="<i2")
            pcm = soxr.resample(samples, rate, gpt_live_webrtc.RATE).astype("<i2", copy=False).tobytes()
        if generation == self.speech_generation and pcm:
            start = self.offset() + round(len(self.audio.pcm) * 500 / gpt_live_webrtc.RATE)
            self.audio.pcm.extend(pcm)
            self.emit({"type": "session.output_transcript.delta", "delta": text + " ",
                       "start_ms": start, "end_ms": start + round(len(pcm) * 500 / gpt_live_webrtc.RATE)})

    def delegate(self, call_id, arguments):
        if not self.transcript or call_id in self.active_tools:
            return
        text, start, end = self.transcript
        self.transcript = None
        self.active_tools.add(call_id)
        self.pending_events.put_nowait({"type": "session.input_transcript.delta", "delta": text + " ",
                                       "start_ms": start, "end_ms": end})
        self.emit({"type": "session.delegation.created", "delegation": {"id": call_id, "target": "client"},
                   "offset_ms": max(self.offset(), end + 1)})
        try:
            text = json.loads(arguments).get("acknowledgment", "")
        except (AttributeError, TypeError, ValueError):
            text = ""
        text = text.strip() if isinstance(text, str) else ""
        task = asyncio.create_task(self.acknowledge(self.speech_generation, text if len(text) <= 240 else ""))
        self.acknowledgments[call_id] = task
        self.tasks.add(task)
        task.add_done_callback(self.task_done)

    async def read_session(self):
        async for event in self.session.events():
            kind = event.get("type")
            item_id = event.get("item_id")
            if kind == "speech_started":
                self.active_input = item_id
                self.interrupted_response = self.response_id
                self.last_voice_start = self.offset()
                self.caller_quiet.clear()
            elif kind == "speech_stopped":
                self.last_voice_end = self.offset()
                self.caller_quiet.set()
            elif kind == "transcript_delta":
                await self.confirm_caller_speech(item_id, event.get("delta", ""), partial=True)
            elif kind == "transcript_completed":
                text = event.get("transcript", "").strip()
                if gpt_live_webrtc.contains_spoken_word(text):
                    await self.confirm_caller_speech(item_id, text, partial=False)
                    end = max(self.last_voice_end, self.last_voice_start + 1)
                    self.transcript = (text, self.last_voice_start, end)
                    self.emit({"type": "session.input_transcript.delta", "delta": text + " ",
                               "start_ms": self.last_voice_start, "end_ms": end}, sideband=False)
                self.confirmed_inputs.discard(item_id)
                self.caller_quiet.set()
            elif kind == "transcript_failed":
                self.confirmed_inputs.discard(item_id)
                self.caller_quiet.set()
            elif kind == "response_started":
                self.response_id = event["response_id"]
                self.response_idle.clear()
                self.audio_start = None
                self.audio_samples = 0
            elif kind == "audio":
                pcm = event["pcm"]
                if self.audio_start is None:
                    self.audio_start = self.offset() + round(len(self.audio.pcm) * 500 / gpt_live_webrtc.RATE)
                self.audio_samples += len(pcm) // 2
                self.audio.pcm.extend(pcm)
            elif kind == "spoken_transcript" and self.audio_start is not None:
                self.emit({"type": "session.output_transcript.delta", "delta": event["transcript"] + " ",
                           "start_ms": self.audio_start,
                           "end_ms": self.audio_start + max(1, round(self.audio_samples * 1000 / gpt_live_webrtc.RATE))})
            elif kind == "tool_call" and event.get("name") == "delegate":
                self.delegate(event["call_id"], event.get("arguments"))
            elif kind == "response_finished":
                self.response_id = None
                self.response_idle.set()
            elif kind == "error":
                code = event.get("error", {}).get("code") or "upstream_error"
                gpt_live_webrtc.LOG.warning("Voice session error (%s)", code)
                self.emit({"type": "error", "error": {"code": code}})
        await self.close("upstream_closed")

    async def read_announcements(self):
        while True:
            content, _, call_id = await self.announcements.get()
            await self.caller_quiet.wait()
            await self.response_idle.wait()
            if call_id in self.active_tools:
                self.active_tools.remove(call_id)
                await self.acknowledgments.pop(call_id)
                await self.session.submit_tool_result(call_id, content)
                await self.respond("Briefly speak the useful facts from the tool result.")
            else:
                await self.respond("Read this app announcement verbatim: " + content)


def create_live_app(realtime_router, speech, voice_credit):
    acknowledgment_speech = (
        speech["openai_tts_base_url"].rstrip("/") + "/audio/speech",
        speech.get("openai_tts_api_key") or "",
        speech["openai_tts_model"],
        speech.get("openai_tts_voice_override") or speech.get("openai_tts_voice"),
        speech["openai_tts_sample_rate"],
    )
    return gpt_live_webrtc.create_app(partial(CallSession.open, realtime_router), GPTLiveCall, acknowledgment_speech, voice_credit)
