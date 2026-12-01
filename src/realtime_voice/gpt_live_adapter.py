"""Adapt the OpenMaus WebRTC call interface to a standard Realtime WebSocket."""

import asyncio
import base64
import json
import os

import httpx
from aiortc import RTCSessionDescription

if __package__:
    from . import webrtc_calls
else:
    import webrtc_calls


class RealtimeCall(webrtc_calls.LiveCall):
    async def begin(self, offer):
        self.voice_credit = getattr(webrtc_calls.app.state, "voice_credit", None) or os.environ.get("SPEECH_ATTRIBUTION")
        self.response_idle = asyncio.Event()
        self.response_idle.set()
        self.transcript = None
        self.active_tools = set()
        self.acknowledgments = {}
        self.response_id = None
        self.interrupted_response = None
        self.audio_start = None
        self.audio_samples = 0
        await self.send({"type": "session.update", "session": {
            "type": "realtime", "instructions": offer.session.instructions + (
                "\nCall delegate for requests that require the OpenMaus bot. Call it at most once per caller turn. "
                "When answering from context, keep the answer short. Never promise to check something without calling delegate. "
                "When delegating, put one natural sentence specific to the caller's request in the tool acknowledgment. "
                "The caller will hear that sentence verbatim once the handoff starts."
            ),
            "output_modalities": ["audio"], "tool_choice": "auto",
            "tools": [{"type": "function", "name": "delegate",
                       "description": "Ask the OpenMaus bot to act on the caller's latest request.",
                       "parameters": {"type": "object", "properties": {
                           "acknowledgment": {"type": "string", "description": "One brief spoken line about this request."},
                       }, "required": ["acknowledgment"], "additionalProperties": False}}],
            "audio": {"input": {"format": {"type": "audio/pcm", "rate": webrtc_calls.RATE},
                                "transcription": {"model": "whisper-1"},
                                "turn_detection": {"type": "server_vad", "create_response": True, "interrupt_response": False}},
                      "output": {"format": {"type": "audio/pcm", "rate": webrtc_calls.RATE}}},
        }})
        async with asyncio.timeout(5):
            while True:
                event = json.loads(await self.upstream.recv())
                if event["type"] == "session.updated":
                    break
                if event["type"] == "error":
                    raise ValueError("Realtime rejected call settings")
        for item in offer.session.input:
            if item.get("type") == "message" and item.get("role") in {"user", "assistant"}:
                await self.send({"type": "conversation.item.create", "item": item})
        await self.peer.setRemoteDescription(RTCSessionDescription(sdp=offer.transport.sdp, type="offer"))
        await self.peer.setLocalDescription(await self.peer.createAnswer())
        self.background(self.read_upstream())
        self.background(self.read_announcements())
        self.background(self.watch_connection())
        return self.peer.localDescription.sdp

    async def respond(self, response):
        await self.response_idle.wait()
        self.response_idle.clear()
        await self.send({"type": "response.create", "response": response})

    async def confirm_caller_speech(self, item_id, text, *, partial):
        if item_id != self.active_input or item_id in self.confirmed_inputs:
            return
        if not webrtc_calls.contains_spoken_word(text):
            return
        self.confirm_speech(item_id, text, partial=partial)
        if self.interrupted_response and self.interrupted_response == self.response_id:
            await self.send({"type": "response.cancel"})

    async def acknowledge(self, generation, text):
        await self.response_idle.wait()
        if generation != self.speech_generation or self.audio_samples or not text:
            return
        try:
            settings = getattr(webrtc_calls.app.state, "acknowledgment_speech", None)
            if settings is not None and not settings:
                return
            url, key, model, voice, rate = settings or (
                os.environ["BRIDGE_SPEECH_URL"], os.environ.get("SPEECH_API_KEY", ""),
                os.environ["SPEECH_MODEL"], os.environ["SPEECH_VOICE"],
                int(os.environ.get("SPEECH_SAMPLE_RATE", str(webrtc_calls.RATE))),
            )
            async with httpx.AsyncClient(timeout=5) as client:
                reply = await client.post(
                    url, headers={"Authorization": "Bearer " + key} if key else {},
                    json={"model": model, "voice": voice, "input": text, "response_format": "pcm"},
                )
                reply.raise_for_status()
        except (httpx.HTTPError, OSError, KeyError) as error:
            webrtc_calls.LOG.warning("Handoff acknowledgment failed (%s)", type(error).__name__)
            return
        pcm = reply.content
        if pcm and rate != webrtc_calls.RATE:
            import numpy as np
            import soxr

            samples = np.frombuffer(pcm, dtype="<i2")
            pcm = soxr.resample(samples, rate, webrtc_calls.RATE).astype("<i2", copy=False).tobytes()
        if generation == self.speech_generation and pcm:
            start = self.offset() + round(len(self.audio.pcm) * 500 / webrtc_calls.RATE)
            self.audio.pcm.extend(pcm)
            self.emit({"type": "session.output_transcript.delta", "delta": text + " ",
                       "start_ms": start, "end_ms": start + round(len(pcm) * 500 / webrtc_calls.RATE)})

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

    async def read_upstream(self):
        async for raw in self.upstream:
            event = json.loads(raw)
            kind = event.get("type")
            item_id = event.get("item_id")
            if kind == "input_audio_buffer.speech_started":
                self.active_input = item_id
                self.interrupted_response = self.response_id
                self.last_voice_start = self.offset()
                self.caller_quiet.clear()
            elif kind == "input_audio_buffer.speech_stopped":
                self.last_voice_end = self.offset()
                self.caller_quiet.set()
            elif kind == "conversation.item.input_audio_transcription.delta":
                await self.confirm_caller_speech(item_id, event.get("delta", ""), partial=True)
            elif kind == "conversation.item.input_audio_transcription.completed":
                text = event.get("transcript", "").strip()
                if webrtc_calls.contains_spoken_word(text):
                    await self.confirm_caller_speech(item_id, text, partial=False)
                    end = max(self.last_voice_end, self.last_voice_start + 1)
                    self.transcript = (text, self.last_voice_start, end)
                    self.emit({"type": "session.input_transcript.delta", "delta": text + " ",
                               "start_ms": self.last_voice_start, "end_ms": end}, sideband=False)
                self.confirmed_inputs.discard(item_id)
                self.caller_quiet.set()
            elif kind == "conversation.item.input_audio_transcription.failed":
                self.confirmed_inputs.discard(item_id)
                self.caller_quiet.set()
            elif kind == "response.created":
                self.response_id = event["response"]["id"]
                self.response_idle.clear()
                self.audio_start = None
                self.audio_samples = 0
            elif kind == "response.output_audio.delta":
                pcm = base64.b64decode(event["delta"])
                if self.audio_start is None:
                    self.audio_start = self.offset() + round(len(self.audio.pcm) * 500 / webrtc_calls.RATE)
                self.audio_samples += len(pcm) // 2
                self.audio.pcm.extend(pcm)
            elif kind == "response.output_audio_transcript.done" and self.audio_start is not None:
                self.emit({"type": "session.output_transcript.delta", "delta": event["transcript"] + " ",
                           "start_ms": self.audio_start,
                           "end_ms": self.audio_start + max(1, round(self.audio_samples * 1000 / webrtc_calls.RATE))})
            elif kind == "response.function_call_arguments.done" and event.get("name") == "delegate":
                self.delegate(event["call_id"], event.get("arguments"))
            elif kind == "response.done":
                self.response_id = None
                self.response_idle.set()
            elif kind == "error":
                code = event.get("error", {}).get("code") or "upstream_error"
                webrtc_calls.LOG.warning("Realtime bridge error (%s)", code)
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
                await self.send({"type": "conversation.item.create", "item": {
                    "type": "function_call_output", "call_id": call_id, "output": content,
                }})
                await self.respond({"tool_choice": "none", "instructions": "Briefly speak the useful facts from the tool result."})
            else:
                await self.respond({"tool_choice": "none", "instructions": "Read this app announcement verbatim: " + content})


webrtc_calls.app.state.call_type = RealtimeCall
app = webrtc_calls.app
