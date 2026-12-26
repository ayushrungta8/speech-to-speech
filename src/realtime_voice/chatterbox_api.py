"""Serve Chatterbox Turbo voices over the speech API, streaming while the speech is generated.

Runs in the Chatterbox environment, apart from the call router. Voices are the reference clips in
CHATTERBOX_VOICES: one `ref-<id>.wav` each, described by `voices.json`.
"""

import json
import logging
import os
import re
import threading
from contextlib import asynccontextmanager
from pathlib import Path
from secrets import compare_digest
from typing import Literal

import httpx
import numpy as np
import torch
from anyio import CancelScope
from chatterbox.models.s3gen.const import S3GEN_SIL
from chatterbox.tts_turbo import ChatterboxTurboTTS, punc_norm
from fastapi import Depends, FastAPI, Header, HTTPException, Request
from fastapi.responses import StreamingResponse
from pydantic import BaseModel, Field
from starlette.concurrency import iterate_in_threadpool, run_in_threadpool
from transformers.generation.logits_process import (LogitsProcessorList, RepetitionPenaltyLogitsProcessor,
                                                    TemperatureLogitsWarper, TopKLogitsWarper, TopPLogitsWarper)

logger = logging.getLogger("uvicorn.error")
RATE = 24000
TOKENS_PER_SECOND = 25
FIRST_TOKENS, NEXT_TOKENS = 16, 30
# Audio held back from each piece and blended into the next, so that the join is not heard.
BLEND = 960
DEFAULT_VOICE = os.environ.get("CHATTERBOX_DEFAULT_VOICE", "f02")
TAG = re.compile(r"\[(?:chuckle|laugh|sigh)\]\s?")


def max_tokens(text):
    """Far more time than this text needs, so only a runaway reaches it."""
    seconds = 4 + len(text) / 8 + sum(c.isdigit() for c in text) / 2
    return min(1000, int(seconds * TOKENS_PER_SECOND))


class Engine:
    # Without this each voice's reference keeps its training graph, several GB in all.
    @torch.no_grad()
    def __init__(self, model_dir, voice_dir):
        self.model = ChatterboxTurboTTS.from_local(model_dir, device="cuda")
        self.voices, self.seeds, self.names = {}, {}, {}
        for voice in json.loads((Path(voice_dir) / "voices.json").read_text()):
            self.model.prepare_conditionals(str(Path(voice_dir) / f"ref-{voice['id']}.wav"))
            self.voices[voice["id"]] = self.model.conds
            self.seeds[voice["id"]] = int(voice.get("chatterbox_seed", voice.get("seed", 0)) or 0)
            self.names[voice["id"]] = voice["label"]
        torch.cuda.empty_cache()
        self.lock = threading.Lock()

    @torch.inference_mode()
    def tokens(self, voice, text):
        """The model's own sampling loop, one speech token at a time."""
        model, t3 = self.model, self.model.t3
        processors = LogitsProcessorList([TemperatureLogitsWarper(0.8), TopKLogitsWarper(1000),
                                          TopPLogitsWarper(0.95), RepetitionPenaltyLogitsProcessor(1.2)])
        words = model.tokenizer(punc_norm(text), return_tensors="pt", padding=True, truncation=True).input_ids.to("cuda")
        start = t3.hp.start_speech_token * torch.ones_like(words[:, :1])
        embeds, _ = t3.prepare_input_embeds(t3_cond=self.voices[voice].t3, text_tokens=words,
                                            speech_tokens=start, cfg_weight=0.0)
        output = t3.tfmr(inputs_embeds=embeds, use_cache=True)
        made, seen = [], start
        for _ in range(max_tokens(text)):
            logits = processors(seen, t3.speech_head(output[0][:, -1:])[:, -1, :])
            token = torch.multinomial(torch.softmax(logits, dim=-1), num_samples=1)
            if token.item() == t3.hp.stop_speech_token:
                return
            made.append(token)
            seen = torch.cat(made, dim=1)
            if token.item() < 6561:
                yield token.item()
            output = t3.tfmr(inputs_embeds=t3.speech_emb(token), past_key_values=output.past_key_values,
                             use_cache=True)
        logger.warning("Speech reached its length limit for %d characters", len(text))

    @torch.inference_mode()
    def render(self, voice, tokens, noise, final):
        """Audio for all the tokens so far. The same noise each time keeps earlier audio the same."""
        s3gen = self.model.s3gen
        speech = torch.tensor([tokens], device="cuda")
        mels = super(type(s3gen), s3gen).forward(
            speech, speech_token_lens=None, ref_wav=None, ref_sr=None, ref_dict=self.voices[voice].gen,
            n_cfm_timesteps=2, finalize=True, noised_mels=noise[:, :, :speech.size(1) * 2])
        # Until the end is known, the last three tokens lack the context the decoder looks ahead for.
        # (The library's own partial mode fails on a shape mismatch, so the tail is dropped here.)
        if not final:
            mels = mels[:, :, :-6]
        wav = s3gen.hift_inference(mels.to(dtype=s3gen.dtype), None)[0]
        wav[:, :len(s3gen.trim_fade)] *= s3gen.trim_fade
        return self.model.watermarker.apply_watermark(wav.squeeze(0).cpu().numpy(), sample_rate=RATE)

    def speech(self, voice, text):
        """Yield the sentence as 16-bit PCM, a piece at a time."""
        with self.lock:
            try:
                yield from self._speech(voice, text)
            finally:
                # Each length of audio needs differently sized buffers, which would otherwise pile up.
                torch.cuda.empty_cache()

    def _speech(self, voice, text):
        torch.manual_seed(self.seeds[voice])
        noise = torch.randn(1, 80, (max_tokens(text) + 3) * 2, device="cuda", dtype=self.model.s3gen.dtype)
        made, sent, held, due = [], 0, None, FIRST_TOKENS
        source = self.tokens(voice, text)
        while True:
            token = next(source, None)
            final = token is None
            if final:
                made += [S3GEN_SIL] * 3
            else:
                made.append(token)
                if len(made) < due:
                    continue
                due += NEXT_TOKENS
            wav = self.render(voice, made, noise, final)[sent:]
            if held is not None:
                fade = np.linspace(0, 1, min(len(held), len(wav)), dtype=np.float32)
                wav[:len(fade)] = held[:len(fade)] * (1 - fade) + wav[:len(fade)] * fade
            keep = 0 if final else BLEND
            piece, held = wav[:len(wav) - keep], wav[len(wav) - keep:].copy()
            sent += len(piece)
            if len(piece):
                yield (np.clip(piece, -1, 1) * 32767).astype("<i2").tobytes()
            if final:
                return


@asynccontextmanager
async def lifespan(app):
    key = (Path(os.environ["CREDENTIALS_DIRECTORY"]) / "speech-api-key").read_bytes().strip()
    if not key:
        raise ValueError("Missing speech API key")
    app.state.bearer = b"Bearer " + key
    app.state.engine = Engine(os.environ["CHATTERBOX_MODEL"], os.environ["CHATTERBOX_VOICES"])
    if not b"".join(app.state.engine.speech(DEFAULT_VOICE, "Okay, I'll take a look.")):
        raise RuntimeError("Speech warmup produced no audio")
    yield


app = FastAPI(lifespan=lifespan, docs_url=None, redoc_url=None, openapi_url=None)


def require_key(request: Request, authorization: str = Header(default="")):
    if not compare_digest(authorization.encode(), request.app.state.bearer):
        raise HTTPException(401, "Invalid API key", headers={"WWW-Authenticate": "Bearer"})


class SpeechRequest(BaseModel):
    model: str = ""
    voice: str = ""
    input: str = Field(min_length=1, max_length=4096)
    response_format: Literal["pcm"] = "pcm"


@app.get("/v1/voices", dependencies=[Depends(require_key)])
def voices(http: Request):
    return {"default": DEFAULT_VOICE, "voices": http.app.state.engine.names}


@app.post("/v1/audio/speech", dependencies=[Depends(require_key)])
async def speech(request: SpeechRequest, http: Request):
    text = request.input.strip()
    if not text:
        raise HTTPException(422, "Enter text to synthesize")
    engine = http.app.state.engine
    voice = request.voice.strip().lower()
    headers = {"Cache-Control": "no-store", "X-PCM-Rate": str(RATE)}
    # The earlier voice stays on its own service.
    if voice == "liora":
        # That model would read the sound tags out.
        text = TAG.sub("", text) or text

        async def relay():
            async with httpx.AsyncClient(timeout=30) as client, client.stream(
                    "POST", os.environ["LIORA_URL"], headers={"Authorization": http.headers["authorization"]},
                    json={"model": "qwen3-tts", "voice": "liora", "input": text, "response_format": "pcm"}) as reply:
                reply.raise_for_status()
                async for chunk in reply.aiter_bytes():
                    yield chunk
        return StreamingResponse(relay(), media_type="audio/pcm", headers=headers)
    # Callers name voices of other providers by default.
    if voice not in engine.voices:
        voice = DEFAULT_VOICE
    chunks = engine.speech(voice, text)

    async def stream():
        try:
            async for chunk in iterate_in_threadpool(chunks):
                yield chunk
        finally:
            with CancelScope(shield=True):
                await run_in_threadpool(chunks.close)

    return StreamingResponse(stream(), media_type="audio/pcm", headers=headers)
