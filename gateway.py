"""OpenMausBot Live session and WebRTC media bridge for Hugging Face speech-to-speech."""

import asyncio
import base64
import json
import logging
import os
import re
from contextlib import aclosing, asynccontextmanager, suppress
from fractions import Fraction
from pathlib import Path
from secrets import compare_digest, token_urlsafe
from threading import Lock
from time import monotonic

import av
import httpx
from aiortc import AudioStreamTrack, RTCConfiguration, RTCIceServer, RTCPeerConnection, RTCSessionDescription
from aiortc.mediastreams import MediaStreamError
from fastapi import FastAPI, HTTPException, Request, WebSocket, WebSocketDisconnect
from pydantic import BaseModel, Field, ValidationError
from websockets.asyncio.client import connect
from websockets.exceptions import WebSocketException

if __package__:
    from .luna import LunaSession
    from .openrouter_voice import OpenRouterProtocolError, OpenRouterSession
else:
    from luna import LunaSession
    from openrouter_voice import OpenRouterProtocolError, OpenRouterSession

LOG = logging.getLogger(__name__)
TIMING = logging.getLogger("uvicorn.error")
RATE = 24000
SAMPLES = 480
DISPLAY_EVENTS = {"session.started", "session.closed", "session.input_transcript.delta", "session.output_transcript.delta", "error"}
WOOF_CREDIT = "Voice by Underdog Woof · https://underdog.ai/woof"
COMMENTARY_BATCH_SECONDS = 0.08
MAX_COMMENTARY_CHUNKS = 3
RESULT_TURN_GRACE_SECONDS = 0.35
HANDOFF_ACK = "Let me check."
VOICE_UNAVAILABLE = "The voice model didn't respond."


def contains_spoken_word(text: str) -> bool:
    untagged = re.sub(r"\[[^\]]*\]|\([^)]*\)|<[^>]*>", "", text)
    return any(char.isalnum() for char in untagged)


class IslaVoice:
    def __init__(self, directory: str):
        from underdog_cpu import Isla

        self.model = Isla(directory)
        self.lock = Lock()

    def pcm(self, text: str) -> bytes:
        import numpy as np

        started = monotonic()
        with self.lock:
            audio = self.model(text)
        if not len(audio) or not np.isfinite(audio).all() or not np.any(audio):
            raise ValueError("Isla did not return usable audio")
        LOG.info("Isla synthesized %.2fs of audio in %.2fs", len(audio) / RATE, monotonic() - started)
        return np.clip(audio * 32768, -32768, 32767).astype("<i2").tobytes()


class Settings(BaseModel):
    model: str
    instructions: str = Field(max_length=12000)
    input: list[dict] = Field(default_factory=list, max_length=8)


class Offer(BaseModel):
    sdp: str = Field(min_length=1, max_length=65536)
    type: str


class Start(BaseModel):
    session: Settings
    transport: Offer


def token(name: str) -> str:
    if name in getattr(app.state, "credential_overrides", {}):
        return app.state.credential_overrides[name]
    return (Path(os.environ["CREDENTIALS_DIRECTORY"]) / name).read_text().strip()


def authorized(header: str) -> bool:
    return compare_digest(header.encode(), ("Bearer " + token("live-token")).encode())


def media_config() -> RTCConfiguration:
    ice_file = Path(os.environ["CREDENTIALS_DIRECTORY"]) / "ice-servers"
    entries = json.loads(ice_file.read_text()) if ice_file.exists() else [{"urls": "stun:stun.cloudflare.com:3478"}]
    return RTCConfiguration(iceServers=[RTCIceServer(**entry) for entry in entries])


class Playback(AudioStreamTrack):
    def __init__(self):
        super().__init__()
        self.pcm = bytearray()
        self.started = None
        self.pts = 0

    async def recv(self):
        if self.readyState != "live":
            raise MediaStreamError
        if self.started is None:
            self.started = monotonic()
        await asyncio.sleep(max(0, self.started + self.pts / RATE - monotonic()))
        data = bytes(self.pcm[:SAMPLES * 2]).ljust(SAMPLES * 2, b"\0")
        del self.pcm[:SAMPLES * 2]
        frame = av.AudioFrame(format="s16", layout="mono", samples=SAMPLES)
        frame.planes[0].update(data)
        frame.sample_rate = RATE
        frame.pts = self.pts
        frame.time_base = Fraction(1, RATE)
        self.pts += SAMPLES
        return frame


class LiveCall:
    def __init__(self, upstream, upstream_id, isla_voice=None, instructions="", model_client=None):
        self.upstream_id = upstream_id
        if isla_voice is not None:
            instructions += (
                "\nSpoken text uses an English voice. Write any words or names from other scripts "
                "in a pronounceable Latin transliteration for speech. Preserve their meaning."
            )
        self.model = OpenRouterSession(instructions, model_client) if model_client else LunaSession(instructions)
        self.isla_voice = isla_voice
        self.voice_credit = WOOF_CREDIT if isla_voice is not None else None
        self.id = "live_" + token_urlsafe(18)
        self.upstream = upstream
        self.peer = RTCPeerConnection(media_config())
        self.audio = Playback()
        self.peer.addTrack(self.audio)
        self.channel = None
        self.sideband = None
        self.pending_events = asyncio.Queue(maxsize=128)
        self.tasks = set()
        self.closed = False
        self.connected = asyncio.Event()
        self.started = monotonic()
        self.last_voice_start = 0
        self.last_voice_end = 0
        self.speech_generation = 0
        self.confirmed_inputs = set()
        self.active_input = None
        self.last_timed_generation = None
        self.caller_turn_pending = 0
        self.result_request = None
        self.result_lock = asyncio.Lock()
        self.caller_turn_ready = asyncio.Event()
        self.caller_turn_ready.set()
        self.announcements: asyncio.Queue[tuple[str, int | None, str | None]] = asyncio.Queue(maxsize=24)
        self.pending_delegations = set()
        self.awaiting_input = False
        self.caller_quiet = asyncio.Event()
        self.caller_quiet.set()

        @self.peer.on("connectionstatechange")
        async def state_changed():
            if self.peer.connectionState == "connected":
                self.connected.set()
            elif self.peer.connectionState in {"failed", "closed"}:
                await self.close()

        @self.peer.on("datachannel")
        def allow_channel(channel):
            if channel.label != "oai-events" or self.channel is not None:
                channel.close()
                return
            self.channel = channel

            @channel.on("open")
            def opened():
                channel.send(json.dumps(self.started_event()))
                if self.voice_credit:
                    channel.send(json.dumps({
                        "type": "session.output_transcript.delta",
                        "delta": self.voice_credit + "\n",
                    }))

            @channel.on("message")
            def caller_event(message):
                event = decode_event(message)
                if event and event.get("type") == "session.close":
                    self.background(self.close())

            if channel.readyState == "open":
                opened()

        @self.peer.on("track")
        def incoming(track):
            if track.kind == "audio":
                self.background(self.receive_audio(track))

    def started_event(self):
        return {"type": "session.started", "session": {"id": self.id}}

    def background(self, coro):
        task = asyncio.create_task(coro)
        self.tasks.add(task)
        task.add_done_callback(self.task_done)

    def task_done(self, task):
        self.tasks.discard(task)
        if not task.cancelled() and (error := task.exception()) is not None:
            LOG.warning("Live call task failed (%s)", type(error).__name__)
            if not self.closed:
                self.background(self.close("error"))

    async def send(self, event):
        await self.upstream.send(json.dumps(event))

    async def begin(self, offer: Start):
        await self.send({"type": "session.update", "session": {
            "type": "realtime", "instructions": offer.session.instructions,
            "output_modalities": ["audio"], "tools": [], "tool_choice": "none",
            "audio": {"input": {"format": {"type": "audio/pcm", "rate": RATE},
                                "turn_detection": {"type": "server_vad", "create_response": False, "interrupt_response": False}},
                      "output": {"format": {"type": "audio/pcm", "rate": RATE}}},
        }})
        async with asyncio.timeout(5):
            while True:
                event = json.loads(await self.upstream.recv())
                if event["type"] == "session.updated":
                    break
                if event["type"] == "error":
                    LOG.warning("Realtime session setup rejected (%s)", event.get("error", {}).get("code"))
                    raise ValueError("Realtime rejected call settings")
        for item in offer.session.input:
            if item.get("type") == "message" and item.get("role") in {"user", "assistant"}:
                await self.send({"type": "conversation.item.create", "item": item})
        await self.peer.setRemoteDescription(RTCSessionDescription(sdp=offer.transport.sdp, type="offer"))
        await self.peer.setLocalDescription(await self.peer.createAnswer())
        self.background(self.read_upstream())
        self.background(self.read_announcements())
        self.background(self.model.warm())
        self.background(self.watch_connection())
        return self.peer.localDescription.sdp

    async def watch_connection(self):
        try:
            await asyncio.wait_for(self.connected.wait(), timeout=24)
        except TimeoutError:
            await self.close("media_connection_failed")

    async def receive_audio(self, track):
        resampler = av.AudioResampler(format="s16", layout="mono", rate=RATE)
        buffered = bytearray()
        try:
            while not self.closed:
                for frame in resampler.resample(await track.recv()):
                    buffered.extend(frame.to_ndarray().tobytes())
                if len(buffered) >= SAMPLES * 2:
                    await self.send({"type": "input_audio_buffer.append", "audio": base64.b64encode(buffered).decode()})
                    buffered.clear()
        except MediaStreamError:
            await self.close()

    def emit(self, event, *, sideband=True):
        if sideband and not self.pending_events.full():
            self.pending_events.put_nowait(event)
        if event["type"] in DISPLAY_EVENTS and self.channel is not None and self.channel.readyState == "open":
            self.channel.send(json.dumps(event))

    def offset(self):
        return round((monotonic() - self.started) * 1000)

    async def route_transcript(self, transcript: str, generation: int, start: int, end: int):
        turn_id = "turn_" + token_urlsafe(12)
        delegated = False

        def handoff():
            nonlocal delegated
            if delegated or generation != self.speech_generation:
                return
            delegated = True
            self.pending_delegations.add(turn_id)
            self.emit({"type": "session.input_transcript.delta", "delta": transcript + " ",
                       "start_ms": start, "end_ms": end})
            self.emit({"type": "session.delegation.created",
                       "delegation": {"id": turn_id, "target": "client"},
                       "offset_ms": max(self.offset(), end + 1)})

        if self.awaiting_input:
            self.awaiting_input = False
            handoff()
            return

        played = False
        TIMING.info("voice turn=%s speech_end_to_transcript_ms=%d", generation, self.offset() - end)

        def speak_early(text):
            nonlocal played
            if generation == self.speech_generation and not self.announcements.full():
                played = True
                self.announcements.put_nowait((text, generation, None))
                return True
            return False

        reply, requested = await self.model_reply("turn", transcript, turn_id, handoff, speak_early)
        if requested and not delegated:
            handoff()
        if generation != self.speech_generation:
            return
        if not delegated:
            self.emit({"type": "session.input_transcript.delta", "delta": transcript + " ",
                       "start_ms": start, "end_ms": end}, sideband=False)
        if (reply or not played) and not self.announcements.full():
            spoken = reply or (HANDOFF_ACK if delegated else VOICE_UNAVAILABLE)
            self.announcements.put_nowait((spoken, generation, None))

    async def model_reply(self, action: str, text: str, job_id: str, on_delegate=None, on_speech=None) -> tuple[str, bool]:
        started = monotonic()
        turn = self.speech_generation

        def first_text():
            TIMING.info("voice turn=%s action=%s request_to_first_text_ms=%d",
                        turn, action, round((monotonic() - started) * 1000))

        try:
            reply = await self.model.request(action, text, job_id, on_delegate, on_speech, first_text)
            TIMING.info("voice turn=%s action=%s request_to_complete_ms=%d",
                        turn, action, round((monotonic() - started) * 1000))
            return reply
        except (OSError, TimeoutError, ValueError, KeyError, httpx.HTTPError) as error:
            if isinstance(error, httpx.HTTPStatusError):
                LOG.warning("Live voice model HTTP %d", error.response.status_code)
            elif isinstance(error, OpenRouterProtocolError):
                LOG.warning("Live voice provider response failed (%s)", str(error))
            else:
                LOG.warning("Live voice model failed (%s)", type(error).__name__)
            self.emit({"type": "error", "error": {"code": "voice_model_failed"}})
            return "", False

    async def handle_caller_turn(self, transcript, generation, start, end):
        try:
            await self.route_transcript(transcript, generation, start, end)
        finally:
            self.caller_turn_pending -= 1
            if not self.caller_turn_pending:
                self.caller_turn_ready.set()

    def confirm_speech(self, item_id, text, *, partial):
        if item_id in self.confirmed_inputs or not contains_spoken_word(text):
            return
        self.confirmed_inputs.add(item_id)
        self.audio.pcm.clear()
        self.speech_generation += 1
        if partial and item_id == self.active_input:
            self.caller_quiet.clear()
        self.interrupt_result()
        TIMING.info("voice speech_confirmed=%s onset_to_confirmation_ms=%d",
                    "partial" if partial else "final", self.offset() - self.last_voice_start)

    async def read_upstream(self):
        async for raw in self.upstream:
            event = json.loads(raw)
            kind = event.get("type")
            item_id = event.get("item_id")
            if kind == "input_audio_buffer.speech_started":
                self.active_input = item_id
                self.last_voice_start = self.offset()
            elif kind == "input_audio_buffer.speech_stopped":
                self.last_voice_end = self.offset()
                self.active_input = None
                self.caller_quiet.set()
            elif kind == "conversation.item.input_audio_transcription.delta":
                if item_id is not None and item_id == self.active_input:
                    self.confirm_speech(item_id, event.get("delta", ""), partial=True)
            elif kind == "conversation.item.input_audio_transcription.completed":
                delta = event.get("transcript", "").strip()
                if contains_spoken_word(delta):
                    self.confirm_speech(item_id, delta, partial=False)
                    end = max(self.last_voice_end, self.last_voice_start + 1)
                    self.caller_turn_pending += 1
                    self.caller_turn_ready.clear()
                    self.background(self.handle_caller_turn(delta, self.speech_generation, self.last_voice_start, end))
                self.confirmed_inputs.discard(item_id)
            elif kind == "conversation.item.input_audio_transcription.failed":
                self.confirmed_inputs.discard(item_id)
            elif kind == "error":
                code = event.get("error", {}).get("code") or "upstream_error"
                LOG.warning("Realtime sent an error (%s)", code)
                self.emit({"type": "error", "error": {"code": code}})
        await self.close("upstream_closed")

    async def read_announcements(self):
        headers = {"Authorization": "Bearer " + token("live-audio-token")}
        async with httpx.AsyncClient(headers=headers, timeout=httpx.Timeout(20, connect=4)) as client:
            while True:
                content, generation, delegation_id = await self.announcements.get()
                await self.caller_quiet.wait()
                if generation is not None and generation != self.speech_generation:
                    continue
                if delegation_id is not None:
                    self.background(self.announce_result(content, delegation_id))
                    continue
                try:
                    await self.speak(client, content)
                except httpx.HTTPError as error:
                    LOG.warning("Call speech failed (%s)", type(error).__name__)
                    self.emit({"type": "error", "error": {"code": "speech_synthesis_failed"}})

    def interrupt_result(self):
        if self.result_request is not None:
            self.result_request.cancel()

    async def wait_for_caller_idle(self):
        while True:
            await self.caller_quiet.wait()
            await self.caller_turn_ready.wait()
            until_idle = RESULT_TURN_GRACE_SECONDS - (self.offset() - self.last_voice_end) / 1000
            if until_idle > 0:
                await asyncio.sleep(until_idle)
                continue
            if self.caller_quiet.is_set() and self.caller_turn_ready.is_set():
                return

    async def announce_result(self, content: str, delegation_id: str):
        queued_at = monotonic()
        await self.wait_for_caller_idle()
        TIMING.info("voice result_wait_for_caller_ms=%d", round((monotonic() - queued_at) * 1000))
        generation = self.speech_generation
        played = False

        def speak_early(text):
            nonlocal played
            if generation == self.speech_generation and not self.announcements.full():
                played = True
                self.announcements.put_nowait((text, generation, None))
                return True
            return False

        result = content.removesuffix("The full answer is in the chat.").rstrip()
        if isinstance(self.model, OpenRouterSession):
            # A cancellable recap must release the model's lock as soon as the caller speaks.
            # Keep only the request holding the dedicated recap lock interruptible.
            async with self.result_lock:
                while True:
                    await self.wait_for_caller_idle()
                    generation = self.speech_generation
                    request = asyncio.create_task(
                        self.model_reply("result", result, delegation_id, on_speech=speak_early)
                    )
                    self.result_request = request
                    try:
                        reply, _ = await request
                        break
                    except asyncio.CancelledError:
                        if self.closed or asyncio.current_task().cancelling():
                            raise
                        TIMING.info("voice recap interrupted by caller")
                        if played:
                            self.pending_delegations.discard(delegation_id)
                            return
                    finally:
                        self.result_request = None
        else:
            reply, _ = await self.model_reply("result", result, delegation_id, on_speech=speak_early)
        self.pending_delegations.discard(delegation_id)
        if (reply or not played) and not self.announcements.full():
            self.announcements.put_nowait((reply or VOICE_UNAVAILABLE, generation if played else None, None))

    async def speech_chunks(self, client, content: str):
        if self.isla_voice is not None:
            try:
                audio = await asyncio.to_thread(self.isla_voice.pcm, content)
            except (ValueError, RuntimeError) as error:
                LOG.warning("Isla synthesis failed (%s)", type(error).__name__)
                raise httpx.DecodingError("The configured call voice could not render this text") from error
            yield audio, RATE
            return

        async with client.stream("POST", os.environ["LIVE_AUDIO_URL"], json={
            "session_id": self.upstream_id, "text": content,
        }) as reply:
            reply.raise_for_status()
            if reply.headers.get("X-PCM-Rate") != "16000":
                raise httpx.DecodingError("Unexpected PCM format")
            async for pcm in reply.aiter_bytes(chunk_size=640):
                yield pcm, 16000

    async def speak(self, client, content: str):
        generation = self.speech_generation
        start_ms = None
        synth_started = monotonic()
        sample_count = 0
        async with aclosing(self.speech_chunks(client, content)) as speech:
            resampler = av.AudioResampler(format="s16", layout="mono", rate=RATE)
            async for pcm, rate in speech:
                if generation != self.speech_generation:
                    return
                source = av.AudioFrame(format="s16", layout="mono", samples=len(pcm) // 2)
                source.planes[0].update(pcm)
                source.sample_rate = rate
                for frame in resampler.resample(source):
                    if start_ms is None:
                        start_ms = self.offset() + round(len(self.audio.pcm) * 500 / RATE)
                        if generation != self.last_timed_generation:
                            TIMING.info("voice turn=%s speech_end_to_queued_audio_ms=%d synthesis_to_audio_ms=%d",
                                        generation, start_ms - self.last_voice_end,
                                        round((monotonic() - synth_started) * 1000))
                            self.last_timed_generation = generation
                    self.audio.pcm.extend(frame.to_ndarray().tobytes())
                    sample_count += frame.samples
            for frame in resampler.resample(None):
                self.audio.pcm.extend(frame.to_ndarray().tobytes())
                sample_count += frame.samples
        if start_ms is not None:
            self.emit({"type": "session.output_transcript.delta", "delta": content + " ",
                       "start_ms": start_ms, "end_ms": start_ms + max(1, round(sample_count * 1000 / RATE))})
        elif generation == self.speech_generation:
            self.emit({"type": "error", "error": {"code": "speech_synthesis_empty"}})

    async def close(self, reason="client_closed"):
        if self.closed:
            return
        self.closed = True
        self.emit({"type": "session.closed", "reason": reason, "usage": {"seconds": self.offset() / 1000}})
        running = [task for task in self.tasks if task is not asyncio.current_task()]
        for task in running:
            task.cancel()
        self.audio.stop()
        try:
            await asyncio.gather(self.peer.close(), self.upstream.close(), self.model.close(), return_exceptions=True)
            await asyncio.gather(*running, return_exceptions=True)
        finally:
            if calls.get(self.id) is self:
                del calls[self.id]


def decode_event(message):
    if not isinstance(message, str) or len(message) > 16000:
        return None
    with suppress(json.JSONDecodeError):
        event = json.loads(message)
        return event if isinstance(event, dict) else None
    return None


calls = {}
starting = asyncio.Lock()


@asynccontextmanager
async def lifespan(app):
    if getattr(app.state, "bridge_only", False):
        app.state.isla_voice = None
        app.state.voice_model_client = None
        try:
            yield
        finally:
            await asyncio.gather(*(call.close() for call in list(calls.values())))
        return
    isla_dir = os.environ.get("WOOF_ISLA_DIR")
    isla_voice = IslaVoice(isla_dir) if isla_dir else None
    app.state.isla_voice = isla_voice
    use_openrouter = os.environ.get("LIVE_MODEL_PROVIDER") == "openrouter"
    headers = {"Authorization": "Bearer " + token("openrouter-api-key")} if use_openrouter else {}
    async with httpx.AsyncClient(headers=headers, timeout=httpx.Timeout(20, connect=4)) as client:
        app.state.voice_model_client = client if use_openrouter else None
        yield
        await asyncio.gather(*(call.close() for call in list(calls.values())))


app = FastAPI(lifespan=lifespan, docs_url=None, redoc_url=None, openapi_url=None)


@app.post("/v1/live/sessions", status_code=201)
async def create_session(request: Request):
    if not authorized(request.headers.get("authorization", "")):
        raise HTTPException(401)
    body = bytearray()
    async for chunk in request.stream():
        if len(body) + len(chunk) > 96000:
            raise HTTPException(413)
        body.extend(chunk)
    try:
        offer = Start.model_validate_json(body)
    except ValidationError:
        raise HTTPException(400, "Invalid Live request") from None
    models = {"hf-speech-to-speech"}
    if getattr(request.app.state, "bridge_only", False):
        models.update(("gpt-live-1", "gpt-live-1.1"))
    if offer.transport.type != "webrtc" or offer.session.model not in models:
        raise HTTPException(400, "Choose model hf-speech-to-speech and WebRTC")
    async with starting:
        if calls:
            raise HTTPException(429, "The GPU is already handling a call")
        call = None
        upstream = None
        try:
            upstream_url = getattr(request.app.state, "realtime_url", None) or os.environ["REALTIME_URL"]
            upstream = await connect(upstream_url, additional_headers={
                "Authorization": "Bearer " + token("realtime-token"),
            }, open_timeout=3, close_timeout=2)
            first = json.loads(await asyncio.wait_for(upstream.recv(), 3))
            if first.get("type") != "session.created":
                raise HTTPException(429, "The GPU is busy")
            call = LiveCall(upstream, first["session"]["id"], request.app.state.isla_voice,
                            offer.session.instructions, request.app.state.voice_model_client)
            calls[call.id] = call
            answer = await asyncio.wait_for(call.begin(offer), 13)
        except (OSError, TimeoutError, WebSocketException, ValueError, HTTPException) as error:
            if call:
                await call.close("setup_failed")
            elif upstream:
                await upstream.close()
            if isinstance(error, HTTPException):
                raise
            LOG.warning("Live setup failed (%s)", type(error).__name__)
            raise HTTPException(502, "Live setup failed") from None
    return {"session": {"id": call.id}, "transport": {"type": "webrtc", "sdp": answer}}


@app.websocket("/v1/live/sessions/{session_id}/attach")
async def attach(socket: WebSocket, session_id: str):
    if not authorized(socket.headers.get("authorization", "")):
        await socket.close(code=1008)
        return
    call = calls.get(session_id)
    if not call or call.closed or call.sideband:
        await socket.close(code=1008)
        return
    call.sideband = socket
    await socket.accept()

    async def deliver():
        await socket.send_json(call.started_event())
        while True:
            event = await call.pending_events.get()
            await socket.send_json(event)
            if event["type"] == "session.closed":
                return

    async def commands():
        loop = asyncio.get_running_loop()
        batch: list[str] = []
        delegation = None
        timer: asyncio.TimerHandle | None = None

        def flush_commentary():
            nonlocal timer
            if timer:
                timer.cancel()
                timer = None
            if batch and not call.closed and not call.announcements.full():
                call.announcements.put_nowait((" ".join(batch), None, delegation or ""))
            batch.clear()

        try:
            while True:
                event = decode_event(await socket.receive_text())
                if not event:
                    continue
                kind = event.get("type")
                content = event.get("content")
                if kind == "session.close":
                    await call.close()
                    return
                if not isinstance(content, str) or not content.strip():
                    continue
                text = content.strip()[:4000]
                if kind == "session.commentary.append":
                    event_delegation = event.get("delegation_id")
                    if not isinstance(event_delegation, str):
                        event_delegation = None
                    if batch and (delegation != event_delegation or len(batch) == MAX_COMMENTARY_CHUNKS):
                        flush_commentary()
                    if not batch:
                        delegation = event_delegation
                        timer = loop.call_later(COMMENTARY_BATCH_SECONDS, flush_commentary)
                    batch.append(text)
                elif kind == "session.instructions.append":
                    call.awaiting_input = event.get("delegation_id") is None
                    flush_commentary()
                    if not call.announcements.full():
                        call.announcements.put_nowait((text, None, None))
        finally:
            if timer:
                timer.cancel()

    outgoing = asyncio.create_task(deliver())
    incoming = asyncio.create_task(commands())
    try:
        finished, _pending = await asyncio.wait((outgoing, incoming), return_when=asyncio.FIRST_COMPLETED)
        if outgoing not in finished and call.closed:
            with suppress(TimeoutError, WebSocketDisconnect, RuntimeError):
                await asyncio.wait_for(asyncio.shield(outgoing), 0.5)
    finally:
        for task in (incoming, outgoing):
            task.cancel()
        await asyncio.gather(incoming, outgoing, return_exceptions=True)
        await call.close()
        with suppress(RuntimeError, WebSocketDisconnect):
            await socket.close()
