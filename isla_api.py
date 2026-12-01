"""Serve the locally installed Woof Isla voice through /v1/audio/speech."""

import io
import logging
import os
import wave
from contextlib import asynccontextmanager
from pathlib import Path
from secrets import compare_digest
from typing import Literal

from fastapi import Depends, FastAPI, Header, HTTPException, Request, Response
from pydantic import BaseModel, Field

if __package__:
    from .gateway import RATE, IslaVoice
else:
    from gateway import RATE, IslaVoice

LOG = logging.getLogger(__name__)


@asynccontextmanager
async def lifespan(app: FastAPI):
    key_file = os.environ.get("ISLA_API_KEY_FILE")
    if key_file is None:
        key_file = Path(os.environ["CREDENTIALS_DIRECTORY"]) / "isla-api-key"
    key = Path(key_file).read_bytes().strip()
    if not key:
        raise ValueError("Isla API key must not be empty")
    app.state.bearer = b"Bearer " + key
    app.state.voice = IslaVoice(os.environ["WOOF_ISLA_DIR"])
    yield


app = FastAPI(lifespan=lifespan, docs_url=None, redoc_url=None, openapi_url=None)


def require_key(request: Request, authorization: str = Header(default="")) -> None:
    if not compare_digest(authorization.encode(), request.app.state.bearer):
        raise HTTPException(401, "Invalid API key", headers={"WWW-Authenticate": "Bearer"})


class SpeechRequest(BaseModel):
    model: Literal["woof-isla"]
    voice: Literal["isla"]
    input: str = Field(min_length=1, max_length=4096)
    response_format: Literal["pcm", "wav"] = "pcm"
    stream_format: Literal["audio"] = "audio"


@app.post("/v1/audio/speech", dependencies=[Depends(require_key)])
def speech(request: SpeechRequest, http: Request) -> Response:
    text = request.input.strip()
    if not text:
        raise HTTPException(422, "Enter text to synthesize")
    try:
        audio = http.app.state.voice.pcm(text)
    except (RuntimeError, ValueError) as error:
        LOG.warning("Isla synthesis failed (%s)", type(error).__name__)
        raise HTTPException(502, "Speech synthesis failed") from None

    media_type = "audio/pcm"
    if request.response_format == "wav":
        buffer = io.BytesIO()
        with wave.open(buffer, "wb") as wav:
            wav.setnchannels(1)
            wav.setsampwidth(2)
            wav.setframerate(RATE)
            wav.writeframes(audio)
        audio = buffer.getvalue()
        media_type = "audio/wav"

    return Response(audio, media_type=media_type, headers={
        "Cache-Control": "no-store",
        "X-PCM-Rate": str(RATE),
        "X-Voice-Attribution": "Voice by Underdog Woof (https://underdog.ai/woof)",
    })
