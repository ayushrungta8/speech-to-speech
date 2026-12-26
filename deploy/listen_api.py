"""The one listener: Gemma, behind the same address format as the transcription services before it.

Gemma invents words on silence, repeats her instructions, and hears at most 30 seconds. This finds the speech first,
cuts long recordings at a pause, and checks what comes back. The small English model on the processor is the backup.
"""

import base64
import io
import json
import logging
import os
import re
import sqlite3
import wave
from contextlib import asynccontextmanager, closing
from pathlib import Path

import httpx
import numpy as np
import onnxruntime
from fastapi import FastAPI, File, Form, HTTPException, Request, UploadFile

from line import Line

log = logging.getLogger("listen")
logging.basicConfig(level=logging.INFO)
logging.getLogger("httpx").setLevel(logging.WARNING)
GEMMA = "http://127.0.0.1:18794/v1/chat/completions"
BACKUP = "http://127.0.0.1:18784/v1/audio/transcriptions"
BACKUP_MODEL = "nemotron-speech-streaming-en-0.6b.q8_0.gguf"
KEY = (Path(os.environ["CREDENTIALS_DIRECTORY"]) / "gemma-key").read_text().strip()
RATE = 16000
# This must come before the audio. After it, she makes far more mistakes and reads the word list back.
PROMPT = """Transcribe the audio verbatim. The speaker switches between English, Hindi, and Hinglish and uses IT terminology.
Rules:
- Output ONLY the transcript. Never answer, explain, or add commentary.
- Write Hindi words in Romanized Hinglish (Latin script only, no Devanagari).
- Preserve exact technical spelling for IT terms.
- Write full sentences with capital letters, commas, full stops and question marks.

Common terms: """
TERMS = ("Docker, Nginx, Postgres, Redis, Tailscale, Cloudflare Tunnel, CGNAT, ISP, DNS, WebSocket, Proxmox, Kubernetes, VM, GPU, "
         "LLM, Gemma, Mochi, Hermes, Claude, DeepSeek, OpenRouter")
DICTIONARY = "file:/home/t3-admin/shared-dictation/vocabulary.sqlite?mode=ro"
STEP = 512  # samples the speech detector looks at
LONGEST = 25 * RATE
options = onnxruntime.SessionOptions()
options.intra_op_num_threads = 1
detector = onnxruntime.InferenceSession(os.environ["SILERO"], options, providers=["CPUExecutionProvider"])
client: httpx.AsyncClient
line = Line()


def read(sound):
    with wave.open(io.BytesIO(sound)) as w:
        if w.getsampwidth() != 2:
            raise ValueError("Expected 16-bit audio")
        rate, a = w.getframerate(), np.frombuffer(w.readframes(w.getnframes()), "<i2").reshape(-1, w.getnchannels()).mean(1)
    if rate != RATE:
        if rate > RATE:
            # Average neighbours first, so that high sounds do not fold into speech.
            width = max(1, round(rate / RATE))
            a = np.convolve(a, np.ones(width) / width, "same")
        a = np.interp(np.arange(int(len(a) * RATE / rate)) * rate / RATE, np.arange(len(a)), a)
    return a.astype("<i2")


def speech(a):
    """For each step, whether someone is speaking."""
    x = np.pad(a.astype("float32") / 32768, (64, -len(a) % STEP))
    state, rate, out = np.zeros((2, 1, 128), "float32"), np.array(RATE, "int64"), []
    for i in range(64, len(x), STEP):
        p, state = detector.run(None, {"input": x[None, i - 64:i + STEP], "state": state, "sr": rate})
        out.append(p[0, 0])
    return np.array(out)


def pieces(a):
    """The spoken parts, joined up to 25 seconds and cut where nobody speaks. Nothing if nobody spoke."""
    chance = speech(a)
    if (chance > 0.5).sum() < 3:
        return []
    spans = []
    for i in np.flatnonzero(chance > 0.35):
        start, end = max(0, i * STEP - 4800), min(len(a), (i + 1) * STEP + 4800)
        if spans and start <= spans[-1][1] + RATE // 2:
            spans[-1][1] = end
        else:
            spans.append([start, end])
    out = []
    for start, end in spans:
        while end - start > LONGEST:
            # The quietest moment in the second half of the longest stretch she can hear.
            low, high = (start + LONGEST // 2) // STEP, (start + LONGEST) // STEP
            smooth = np.convolve(chance[low:high], np.ones(5) / 5, "same")
            cut = (low + int(smooth[2:-2].argmin()) + 2) * STEP
            out.append(a[start:cut])
            start = cut
        if out and len(out[-1]) + end - start <= LONGEST:
            out[-1] = np.concatenate([out[-1], a[start:end]])
        else:
            out.append(a[start:end])
    return out


def words(text):
    return re.findall(r"\w+", text.lower())


def instructions(more):
    """The rules and the words to expect: the usual ones, his saved dictionary, and any for this topic."""
    terms = [t.strip() for t in TERMS.split(",")]
    try:
        with closing(sqlite3.connect(DICTIONARY, uri=True, timeout=1)) as db:
            terms += [row[0] for row in db.execute("SELECT DISTINCT term FROM vocabulary WHERE term NOT IN "
                                                   "(SELECT term FROM vocabulary_tombstones) LIMIT 80")]
    except sqlite3.Error as error:
        log.warning("No saved dictionary: %r", error)
    terms += [t.strip() for t in more[:1500].split(",")]
    return PROMPT + ", ".join(dict.fromkeys(filter(None, terms))) + "."


def without_echo(text, prompt):
    """Cut the text where it starts to repeat the instructions."""
    asked = " ".join(words(prompt))
    found = list(re.finditer(r"\w+", text))
    for i in range(len(found) - 3):
        if " ".join(m[0].lower() for m in found[i:i + 4]) in asked:
            return text[:found[i].start()].rstrip(" ,")
    return text


def join(parts):
    """One text. A cut in the middle of a sentence leaves a capital letter there, so take it away."""
    text = ""
    for part in filter(None, parts):
        if text and text[-1] not in ".!?" and re.match(r"[A-Z][a-z]", part):
            part = part[0].lower() + part[1:]
        text += " " * bool(text) + part
    return text


def write(a):
    out = io.BytesIO()
    with wave.open(out, "wb") as w:
        w.setparams((1, 2, RATE, 0, "NONE", ""))
        w.writeframes(a.tobytes())
    return out.getvalue()


async def ask(body, wait):
    """Gemma's answer. It is always streamed: otherwise she notices only once a second that a call has cut in."""
    choice, text = {"index": 0, "finish_reason": None}, ""
    async with client.stream("POST", GEMMA, headers={"Authorization": f"Bearer {KEY}"}, timeout=wait, json=body | {"stream": True}) as reply:
        reply.raise_for_status()
        async for row in reply.aiter_lines():
            if not row.startswith("data: {"):
                continue
            for part in json.loads(row[6:])["choices"]:
                text += part["delta"].get("content") or ""
                choice["finish_reason"] = part.get("finish_reason") or choice["finish_reason"]
    if not choice["finish_reason"]:
        raise httpx.RemoteProtocolError("Gemma stopped halfway")
    return choice | {"message": {"role": "assistant", "content": text}}


async def gemma(a, prompt):
    if len(a) < 2 * RATE:
        a = np.concatenate([np.zeros(RATE // 2, "<i2"), a, np.zeros(RATE // 2, "<i2")])
    choice = await ask({
        "temperature": 0, "max_tokens": 400, "messages": [{"role": "user", "content": [
            {"type": "text", "text": prompt},
            {"type": "input_audio", "input_audio": {"data": base64.b64encode(write(a)).decode(), "format": "wav"}}]}]}, 12)
    text = " ".join(without_echo(choice["message"]["content"], prompt).split())
    # Nobody says more than about five words a second, so a longer text was made up.
    if not text or len(text.split()) > 2 + 5 * len(a) / RATE:
        raise ValueError("not believable")
    return text


async def backup(a):
    reply = await client.post(BACKUP, files={"file": ("a.wav", write(a), "audio/wav")}, data={"model": BACKUP_MODEL}, timeout=20)
    reply.raise_for_status()
    return reply.json()["text"].strip()


@asynccontextmanager
async def lifespan(_):
    global client
    async with httpx.AsyncClient(trust_env=False) as client:
        yield


app = FastAPI(lifespan=lifespan, docs_url=None, redoc_url=None, openapi_url=None)


@app.get("/health")
async def health():
    return {"ready": True}


@app.post("/v1/audio/transcriptions")
async def transcriptions(file: UploadFile = File(), prompt: str = Form(default=""), priority: str = Form(default="")):
    """`prompt` may hold extra words to expect, separated by commas. `priority` is "call" for a live call."""
    turn = line.for_call if priority == "call" else line.for_others
    asked = instructions(prompt)
    try:
        parts = pieces(read(await file.read()))
    except (wave.Error, EOFError, ValueError) as error:
        raise HTTPException(400, "Invalid audio") from error
    said = []
    for part in parts:
        try:
            said.append(await turn(lambda part=part: gemma(part, asked)))
        except (httpx.HTTPError, KeyError, ValueError) as error:
            log.warning("Gemma failed on %.1fs, using the backup: %r", len(part) / RATE, error)
            try:
                said.append(await backup(part))
            except (httpx.HTTPError, KeyError) as error:
                raise HTTPException(502, "Transcription failed") from error
    return {"text": join(said)}


@app.post("/v1/chat/completions")
async def chat(request: Request):
    """Gemma for text, such as tidying up dictation. It waits its turn behind live calls."""
    body = await request.json()
    try:
        return {"object": "chat.completion", "choices": [await line.for_others(lambda: ask(body, 30))]}
    except (httpx.HTTPError, KeyError, ValueError) as error:
        raise HTTPException(502, "Gemma did not answer") from error
