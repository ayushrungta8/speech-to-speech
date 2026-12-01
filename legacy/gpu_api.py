"""Authentication and a read-aloud API in front of the upstream Realtime server."""

import io
import logging
import os
import wave
from pathlib import Path
from secrets import compare_digest
from threading import Lock
from typing import Literal

from anyio import to_thread
from fastapi import HTTPException, Response
from fastapi.responses import StreamingResponse
from pydantic import BaseModel, Field
from starlette.datastructures import Headers

from speech_to_speech.LLM.language_model import LanguageModelHandler
from speech_to_speech.TTS.qwen3_tts_handler import PIPELINE_SR, Qwen3TTSHandler
from speech_to_speech.api.openai_realtime import server
from speech_to_speech.api.openai_realtime.pipeline_unit import SessionState
from speech_to_speech.cli import main
from speech_to_speech.pipeline.console import console


class SpeechRequest(BaseModel):
    input: str = Field(min_length=1, max_length=3000)
    model: str = "qwen3-tts"
    voice: Literal["default"] = "default"
    response_format: Literal["wav"] = "wav"


class LiveSpeechRequest(BaseModel):
    session_id: str = Field(min_length=1, max_length=100)
    text: str = Field(min_length=1, max_length=4000)


class RequireCredential:
    def __init__(self, app, realtime_token: bytes, openmaus_token: bytes, live_audio_token: bytes):
        self.app = app
        self.bearer = b"Bearer " + realtime_token
        self.openmaus_token = openmaus_token
        self.live_audio_bearer = b"Bearer " + live_audio_token

    async def __call__(self, scope, receive, send):
        kind = scope["type"]
        if kind == "lifespan":
            await self.app(scope, receive, send)
            return

        path = scope["path"]
        parts = path.split("/", 3)
        headers = Headers(scope=scope)
        authorization = headers.get("authorization", "").encode("latin-1")
        if (
            kind == "http" and len(parts) == 4 and parts[1] == "omb"
            and compare_digest(parts[2].encode(), self.openmaus_token)
            and parts[3] in {"v1/audio/speech", "v1/audio/voices"}
        ):
            scope = dict(scope, path="/" + parts[3], raw_path=b"/" + parts[3].encode())
        elif not compare_digest(authorization, self.live_audio_bearer if path == "/lab/live-speech" else self.bearer):
            if kind == "websocket":
                await send({"type": "websocket.close", "code": 1008})
            else:
                await Response(status_code=401, headers={"WWW-Authenticate": "Bearer"})(scope, receive, send)
            return

        await self.app(scope, receive, send)


def serialize_tts(handler: Qwen3TTSHandler) -> None:
    generate = handler._process_custom_voice
    lock = Lock()

    def serial_generate(*args, **kwargs):
        with lock:
            yield from generate(*args, **kwargs)

    handler._process_custom_voice = serial_generate


def pcm_blocks(handler: Qwen3TTSHandler, text: str):
    for block in handler._process_custom_voice(text):
        yield bytes(block) if isinstance(block, bytes) else block.astype("<i2", copy=False).tobytes()


def render_wav(handler: Qwen3TTSHandler, text: str) -> bytes:
    blocks = list(pcm_blocks(handler, text))
    if not blocks:
        raise RuntimeError("Qwen3-TTS returned no audio")
    buffer = io.BytesIO()
    with wave.open(buffer, "wb") as audio:
        audio.setnchannels(1)
        audio.setsampwidth(2)
        audio.setframerate(PIPELINE_SR)
        audio.writeframes(b"".join(blocks))
    return buffer.getvalue()


def wrap_app(create_app):
    def create_lab_app(pool, stop_event, llm_proxy_config=None):
        credentials = Path(os.environ["CREDENTIALS_DIRECTORY"])
        app = create_app(pool, stop_event, llm_proxy_config)
        app.add_middleware(
            RequireCredential,
            realtime_token=(credentials / "realtime-token").read_bytes().strip(),
            openmaus_token=(credentials / "openmaus-token").read_bytes().strip(),
            live_audio_token=(credentials / "live-audio-token").read_bytes().strip(),
        )
        # The OpenMaus client stores its TTS credential in the server URL.
        logging.getLogger("uvicorn.access").addFilter(lambda record: False)
        tts = {unit.index: next(h for h in unit.handlers if isinstance(h, Qwen3TTSHandler)) for unit in pool}

        for handler in tts.values():
            serialize_tts(handler)

        @app.post("/lab/live-speech")
        async def live_speech(request: LiveSpeechRequest):
            unit = next((candidate for candidate in pool if candidate.session
                         and candidate.session.session_id == request.session_id), None)
            if unit is None:
                raise HTTPException(404, "Live session ended")
            return StreamingResponse(pcm_blocks(tts[unit.index], request.text),
                                     media_type="application/octet-stream",
                                     headers={"Cache-Control": "no-store", "X-PCM-Rate": str(PIPELINE_SR)})

        @app.get("/v1/audio/voices")
        async def voices():
            return {"voices": [{"filename": "default", "display_name": "Qwen3-TTS · Aiden"}]}

        @app.post("/v1/audio/speech")
        async def speech(request: SpeechRequest):
            text = request.input.strip()
            if not text:
                raise HTTPException(422, "Enter text to synthesize")
            unit = next((candidate for candidate in pool if candidate.session is None), None)
            if unit is None:
                raise HTTPException(503, "Speech pipeline is busy")
            # Reserve the same pipeline slot used by upstream Realtime connections.
            unit.session = SessionState(transport=None)
            try:
                audio = await to_thread.run_sync(render_wav, tts[unit.index], text)
            except Exception as error:
                logging.getLogger(__name__).error("Read-aloud synthesis failed (%s)", type(error).__name__)
                raise HTTPException(502, "Speech synthesis failed") from error
            finally:
                unit.session = None
            return Response(audio, media_type="audio/wav", headers={"Cache-Control": "no-store"})

        return app

    return create_lab_app


def allow_slow_warmup(warmup):
    def wait_for_first_cuda_token(handler):
        if handler.backend == "mlx":
            return warmup(handler)
        # Cold CUDA kernels can miss the upstream one-second streamer deadline.
        timeout = handler.streamer.timeout
        handler.streamer.timeout = 20.0
        try:
            return warmup(handler)
        finally:
            handler.streamer.timeout = timeout

    return wait_for_first_cuda_token


if __name__ == "__main__":
    LanguageModelHandler.warmup = allow_slow_warmup(LanguageModelHandler.warmup)
    console.quiet = True
    server.create_app = wrap_app(server.create_app)
    main()
