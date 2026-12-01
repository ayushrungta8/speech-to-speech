"""GPT-Live WebRTC media and session lifecycle."""

import asyncio
import json
import logging
import os
import re
from contextlib import asynccontextmanager, suppress
from fractions import Fraction
from pathlib import Path
from secrets import token_urlsafe
from time import monotonic

import av
from aiortc import AudioStreamTrack, RTCConfiguration, RTCIceServer, RTCPeerConnection
from aiortc.mediastreams import MediaStreamError
from fastapi import FastAPI, HTTPException, Request, WebSocket, WebSocketDisconnect
from pydantic import BaseModel, Field, ValidationError

from .realtime_adapter import PCM_RATE as RATE, PipelineBusy

LOG = logging.getLogger(__name__)
TIMING = logging.getLogger("uvicorn.error")
SAMPLES = 480
DISPLAY_EVENTS = {"session.started", "session.closed", "session.input_transcript.delta", "session.output_transcript.delta", "error"}
COMMENTARY_BATCH_SECONDS = 0.08
MAX_COMMENTARY_CHUNKS = 3


def contains_spoken_word(text: str) -> bool:
    untagged = re.sub(r"\[[^\]]*\]|\([^)]*\)|<[^>]*>", "", text)
    return any(char.isalnum() for char in untagged)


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
    def __init__(self, session, state):
        self.voice_credit = state.voice_credit
        self.acknowledgment_speech = state.acknowledgment_speech
        self.calls = state.calls
        self.id = "live_" + token_urlsafe(18)
        self.session = session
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
        self.announcements: asyncio.Queue[tuple[str, int | None, str | None]] = asyncio.Queue(maxsize=24)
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
                    await self.session.append_audio(buffered)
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

    def confirm_speech(self, item_id, text, *, partial):
        if item_id in self.confirmed_inputs or not contains_spoken_word(text):
            return
        self.confirmed_inputs.add(item_id)
        self.audio.pcm.clear()
        self.speech_generation += 1
        if partial and item_id == self.active_input:
            self.caller_quiet.clear()
        TIMING.info("voice speech_confirmed=%s onset_to_confirmation_ms=%d",
                    "partial" if partial else "final", self.offset() - self.last_voice_start)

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
            await asyncio.gather(self.peer.close(), self.session.close(), return_exceptions=True)
            await asyncio.gather(*running, return_exceptions=True)
        finally:
            if self.calls.get(self.id) is self:
                del self.calls[self.id]


def decode_event(message):
    if not isinstance(message, str) or len(message) > 16000:
        return None
    with suppress(json.JSONDecodeError):
        event = json.loads(message)
        return event if isinstance(event, dict) else None
    return None


@asynccontextmanager
async def lifespan(app):
    try:
        yield
    finally:
        await asyncio.gather(*(call.close() for call in list(app.state.calls.values())))


async def create_session(request: Request):
    state = request.app.state
    body = bytearray()
    async for chunk in request.stream():
        if len(body) + len(chunk) > 96000:
            raise HTTPException(413)
        body.extend(chunk)
    try:
        offer = Start.model_validate_json(body)
    except ValidationError:
        raise HTTPException(400, "Invalid Live request") from None
    models = {"gpt-live-1", "gpt-live-1.1", "hf-speech-to-speech"}
    if offer.transport.type != "webrtc" or offer.session.model not in models:
        raise HTTPException(400, "Choose a GPT-Live model and WebRTC")
    async with state.starting:
        if state.calls:
            raise HTTPException(429, "Another Live call is active")
        call = None
        session = None
        try:
            session = await state.open_session()
            call = state.call_type(session, state)
            state.calls[call.id] = call
            answer = await asyncio.wait_for(call.begin(offer), 13)
        except PipelineBusy:
            raise HTTPException(429, "The Realtime service is busy") from None
        except (OSError, TimeoutError, ValueError, asyncio.CancelledError) as error:
            if call:
                await call.close("setup_failed")
            elif session:
                await session.close()
            if isinstance(error, asyncio.CancelledError):
                raise
            LOG.warning("Live setup failed (%s)", type(error).__name__)
            raise HTTPException(502, "Live setup failed") from None
    return {"session": {"id": call.id}, "transport": {"type": "webrtc", "sdp": answer}}


async def attach(socket: WebSocket, session_id: str):
    call = socket.app.state.calls.get(session_id)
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


def create_app(open_session, call_type, acknowledgment_speech, voice_credit):
    app = FastAPI(lifespan=lifespan, docs_url=None, redoc_url=None, openapi_url=None)
    app.state.calls = {}
    app.state.starting = asyncio.Lock()
    app.state.open_session = open_session
    app.state.call_type = call_type
    app.state.acknowledgment_speech = acknowledgment_speech
    app.state.voice_credit = voice_credit
    app.add_api_route("/v1/live/sessions", create_session, methods=["POST"], status_code=201)
    app.add_api_websocket_route("/v1/live/sessions/{session_id}/attach", attach)
    return app
