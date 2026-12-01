"""GPT-Live WebRTC media, authentication, and call lifecycle."""

import asyncio
import base64
import json
import logging
import os
import re
from contextlib import asynccontextmanager, suppress
from fractions import Fraction
from pathlib import Path
from secrets import compare_digest, token_urlsafe
from time import monotonic

import av
from aiortc import AudioStreamTrack, RTCConfiguration, RTCIceServer, RTCPeerConnection
from aiortc.mediastreams import MediaStreamError
from fastapi import FastAPI, HTTPException, Request, WebSocket, WebSocketDisconnect
from pydantic import BaseModel, Field, ValidationError
from websockets.asyncio.client import connect
from websockets.exceptions import WebSocketException

LOG = logging.getLogger(__name__)
TIMING = logging.getLogger("uvicorn.error")
RATE = 24000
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
    def __init__(self, upstream):
        self.voice_credit = None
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

    async def send(self, event):
        await self.upstream.send(json.dumps(event))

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
            await asyncio.gather(self.peer.close(), self.upstream.close(), return_exceptions=True)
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
    try:
        yield
    finally:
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
    models = {"gpt-live-1", "gpt-live-1.1", "hf-speech-to-speech"}
    if offer.transport.type != "webrtc" or offer.session.model not in models:
        raise HTTPException(400, "Choose a GPT-Live model and WebRTC")
    async with starting:
        if calls:
            raise HTTPException(429, "Another Live call is active")
        call = None
        upstream = None
        try:
            upstream_url = getattr(request.app.state, "realtime_url", None) or os.environ["REALTIME_URL"]
            upstream = await connect(upstream_url, additional_headers={
                "Authorization": "Bearer " + token("realtime-token"),
            }, open_timeout=3, close_timeout=2)
            first = json.loads(await asyncio.wait_for(upstream.recv(), 3))
            if first.get("type") != "session.created":
                raise HTTPException(429, "The Realtime service is busy")
            call = request.app.state.call_type(upstream)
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
