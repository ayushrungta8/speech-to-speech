"""The one voice: Maya 2 Native, for normal calls and the discussion page. English, Hindi and the two mixed."""

import os
import re
import sys
import threading
import time
from hmac import compare_digest
from pathlib import Path

HERE = Path(__file__).with_name("maya")
sys.path.insert(0, str(HERE / "engine"))

import torch  # noqa: E402
from fastapi import FastAPI, Header, HTTPException  # noqa: E402
from fastapi.responses import StreamingResponse  # noqa: E402
from pydantic import BaseModel, Field  # noqa: E402

from maya3 import Maya3TTS  # noqa: E402
from spoken import plain  # noqa: E402

KEYS = [(Path(os.environ["CREDENTIALS_DIRECTORY"]) / name).read_text().strip().encode() for name in ("page-key", "calls-key")]
DEFAULT = "tanushree"
# Sound tags from the earlier voices, which this one would read out.
TAGS = re.compile(r"\[[a-z ]{1,16}\]\s?", re.I)
# Never take the last of the card: the listening model shares it.
torch.cuda.set_per_process_memory_fraction(float(os.environ.get("MAYA_FRACTION", "0.5")))
maya = Maya3TTS.from_pretrained(str(HERE / "weights"), max_seats=int(os.environ.get("MAYA_SEATS", "4")),
                                capacity=1024, max_inline_rows=128)
VOICES = {name.lower() for name in maya.voices} - {"plain"}
print(f"Weights in {maya.engine.load_s:.0f}s, warm-up {maya.engine.warmup_s:.0f}s, "
      f"{torch.cuda.max_memory_reserved() / 2**20:.0f} MiB at most", flush=True)


def watch():
    """A failed engine cannot recover by itself. Leave, and systemd starts a new one."""
    while not maya.engine.failed:
        time.sleep(2)
    print("Engine failed:", maya.engine.failed, flush=True)
    os._exit(1)


threading.Thread(target=watch, daemon=True).start()
app = FastAPI(docs_url=None, redoc_url=None, openapi_url=None)


class Speech(BaseModel):
    voice: str = DEFAULT
    input: str = Field(min_length=1, max_length=4096)


@app.get("/health")
def health():
    return {"ready": not maya.engine.failed}


@app.post("/v1/audio/speech")
def speech(body: Speech, authorization: str = Header(default="")):
    if not any([compare_digest(authorization.encode(), b"Bearer " + key) for key in KEYS]):
        raise HTTPException(401)
    voice = body.voice.strip().lower()
    # Callers name voices of other providers by default.
    voice = voice if voice in VOICES else DEFAULT
    text = plain(TAGS.sub("", body.input)) or "Hm."
    language = "hi" if re.search("[\u0900-\u097f]", text) else "en"

    def sound():
        for chunk in maya.stream(text, lang=language, voice=voice, normalize=True, timeout=20):
            yield chunk.astype("<i2", copy=False).tobytes()

    return StreamingResponse(sound(), media_type="audio/pcm;rate=24000;channels=1")
