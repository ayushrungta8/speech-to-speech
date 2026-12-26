"""Say a short filler while the reply is still being prepared.

A small model picks it from the words heard so far. A filler is never part of the
conversation, and it is dropped as soon as the user speaks again.
"""

import asyncio
import logging
import os
import re
from collections import deque
from pathlib import Path
from time import monotonic

import httpx
import numpy as np

logger = logging.getLogger(__name__)
# Each filler and the moment it suits. Check a new one by ear or length: the voice can ramble on a short sound.
CHOICES = (
    ("Yeah.", "they are telling a story or explaining something, and it is just carrying on"),
    ("Oh?", "their story takes a turn or sets something up"),
    ("Really?", "they said something surprising"),
    ("Wow.", "they said something impressive or big"),
    ("Oh nice!", "they shared good news"),
    ("Oh, great!", "something worked out for them"),
    ("Haha.", "they said something funny"),
    ("Oh no.", "something went wrong"),
    ("Ah, sorry.", "they shared a loss or something painful"),
    ("Oh, that's tough.", "they are struggling or worn out"),
    ("I hear you.", "they are venting or complaining"),
    ("So,", "they asked for an explanation or advice"),
    ("Okay.", "they asked you to do or check something"),
)
FILLERS = tuple(text for text, _ in CHOICES)
PROMPT = (
    "You are the listener on a voice call. Just before the full reply, you may say one short filler. "
    "Read the recent conversation and pick the one a warm, attentive friend would say to the latest words, "
    "which may be cut off. When they are telling a story, react to it as a listener. Never sound cheerful about "
    "bad news. Pick 0 (silence) for greetings, thanks, yes or no, a request to stop, a correction, a short "
    "factual question, or whenever nothing fits. Reply with only the number.\n0=silence\n"
    + "\n".join(f"{n}={text} when {moment}" for n, (text, moment) in enumerate(CHOICES, 1))
)
# How long after the final transcript the reply may take before a filler is said.
WAIT_SECONDS = 0.4
# A pick made from fewer of the words than this is out of date.
COVERAGE = 0.6
clips = {}  # by voice, then by filler
client = None


def http():
    global client
    if client is None:
        client = httpx.AsyncClient(timeout=3, limits=httpx.Limits(keepalive_expiry=60))
    return client


async def pick(text, history=()):
    """Return the chosen filler, or an empty string for silence."""
    response = await http().post(
        os.environ["INFERENCE_BASE_URL"].rstrip("/") + "/chat/completions",
        headers={"Authorization": "Bearer " + os.environ["INFERENCE_API_KEY"]},
        json={"model": os.environ.get("REALTIME_FILLER_MODEL", "qwen/qwen3.5-9b"), "temperature": 0, "max_tokens": 5,
              "reasoning": {"enabled": False},
              "provider": {"sort": "latency", "data_collection": "deny", "zdr": True},
              "messages": [{"role": "system", "content": PROMPT}, {"role": "user", "content": "\n".join([*history, "Latest words from them: " + text])}]},
    )
    response.raise_for_status()
    found = re.search(r"\d+", response.json()["choices"][0]["message"].get("content") or "")
    number = int(found[0]) if found else 0
    return FILLERS[number - 1] if 0 < number <= len(FILLERS) else ""


def slug(text):
    return re.sub(r"[^a-z]", "", text.lower())


def recorded(voice):
    """Clips checked and saved ahead of time, for voices that ramble on a short sound."""
    root = os.environ.get("REALTIME_FILLER_DIR")
    if not root:
        return None
    names = {path.name: path for path in Path(root).iterdir() if path.is_dir()}
    # An unknown name is spoken by the default voice, and Liora is made live.
    if voice == "liora":
        return None
    folder = names.get(voice) or names.get(os.environ.get("SPEECH_VOICE", ""))
    if folder is None:
        return None
    return {text: (folder / f"{slug(text)}.pcm").read_bytes()
            for text in FILLERS if (folder / f"{slug(text)}.pcm").exists()}


def trim(pcm):
    samples = np.frombuffer(pcm[:len(pcm) // 2 * 2], dtype=np.int16)
    loud = np.flatnonzero(np.abs(samples.astype(np.int32)) > 400)
    return samples[loud[0]:loud[-1] + 1].tobytes() if loud.size else b""


async def load_clips(voice):
    """Speak each filler once, in the same voice as the replies."""
    spoken = clips.setdefault(voice, {})
    saved = recorded(voice)
    if saved is not None:
        spoken.update(saved)
        return
    for text in FILLERS:
        if text in spoken:
            continue
        try:
            response = await http().post(
                os.environ["SPEECH_BASE_URL"].rstrip("/") + "/audio/speech", timeout=20,
                headers={"Authorization": "Bearer " + os.environ.get("SPEECH_API_KEY", "")},
                json={"model": os.environ["SPEECH_MODEL"], "voice": voice,
                      "input": text, "response_format": "pcm"},
            )
            response.raise_for_status()
        except (httpx.HTTPError, KeyError):
            logger.warning("Filler: could not prepare %r", text)
            continue
        clip = trim(response.content)
        # A much longer clip means the voice added words of its own.
        if 0 < len(clip) <= 24000 * 2 * 3 // 2:
            spoken[text] = clip


class Filler:
    def __init__(self, play, blocked, voice=None):
        self.play, self.blocked = play, blocked
        self.voice = voice or os.environ.get("SPEECH_VOICE", "")
        self.guess = (0, "")
        self.guessing = self.pending = self.heard = None
        self.recent = deque(maxlen=2)
        self.history = deque(maxlen=4)
        self.loading = asyncio.create_task(load_clips(self.voice))

    async def _pick(self, text):
        started = monotonic()
        try:
            choice = await pick(text, self.history)
        except (httpx.HTTPError, KeyError, ValueError, IndexError, TypeError):
            logger.warning("Filler: the picker failed")
            return None
        logger.info("Filler: picked %r in %.2fs", choice, monotonic() - started)
        return choice

    async def _guess(self, text):
        choice = await self._pick(text)
        if choice is not None:
            self.guess = (len(text.split()), choice)

    def partial(self, text):
        if len(text.split()) >= 3 and (self.guessing is None or self.guessing.done()):
            self.guessing = asyncio.create_task(self._guess(text))

    def note(self, speaker, text):
        """Remember what was said, so that the next pick follows the conversation."""
        if text.strip():
            self.history.append(f"{speaker}: {text.strip()[-300:]}")

    def cancel(self):
        """The reply has started, or the user is speaking again."""
        if self.pending is not None:
            if not self.pending.done():
                logger.info("Filler: not needed, the reply or the user got there first")
            self.pending.cancel()
            self.pending = None

    def final(self, text, turn_id=None):
        # The engine can pass the same transcript through more than once.
        if (turn_id, text) == self.heard:
            return
        self.heard = (turn_id, text)
        self.cancel()
        guess, self.guess = self.guess, (0, "")
        if self.guessing is not None:
            self.guessing.cancel()
        if len(text.split()) >= 3:
            self.pending = asyncio.create_task(self._say(text, guess))
        self.note("Them", text)

    async def _say(self, text, guess):
        started = monotonic()
        latest = asyncio.create_task(self._pick(text))
        done, _ = await asyncio.wait({latest}, timeout=WAIT_SECONDS)
        choice = latest.result() if done else None
        if choice is None:
            latest.cancel()
            words, choice = guess
            if words < COVERAGE * len(text.split()):
                choice = ""
        await asyncio.sleep(max(0.0, started + WAIT_SECONDS - monotonic()))
        # Saying the same thing again sounds mechanical.
        if choice in self.recent:
            choice = ""
        reason = self.blocked()
        spoken = clips.get(self.voice, {})
        if choice in spoken and not reason:
            self.recent.append(choice)
            logger.info("Filler: saying %r", choice)
            self.play(spoken[choice])
        else:
            logger.info("Filler: silent (%s)", reason or "nothing fitting")
