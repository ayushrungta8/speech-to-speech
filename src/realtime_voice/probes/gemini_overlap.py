"""Try a spoken correction during Gemini Live playback on an isolated router."""

import argparse
import asyncio
import base64
import json
import logging
import re
from pathlib import Path
from time import monotonic

from websockets.asyncio.client import connect

from realtime_voice.gemini_live import GEMINI_PATH
from realtime_voice.probes.realtime import FRAME_BYTES, RATE, spoken_pcm


OPENING = (
    "Describe in several sentences the plan for our meeting at the lighthouse on Friday. "
    "Mention the day and location first."
)
CORRECTION = "Actually, Saturday. Same place."
LOG = logging.getLogger(__name__)


async def send_audio(socket, pcm):
    start = monotonic()
    for frame, index in enumerate(range(0, len(pcm), FRAME_BYTES), start=1):
        data = base64.b64encode(pcm[index:index + FRAME_BYTES]).decode("ascii")
        await socket.send(json.dumps({"realtimeInput": {
            "audio": {"mimeType": f"audio/pcm;rate={RATE}", "data": data},
        }}))
        await asyncio.sleep(max(0, start + frame / 50 - monotonic()))


async def receive(socket):
    event = json.loads(await socket.recv())
    if "error" in event:
        raise RuntimeError("Gemini Live returned an error")
    return event


def audio_bytes(content):
    size = 0
    audible = False
    for part in content.get("modelTurn", {}).get("parts", []):
        data = part.get("inlineData")
        if data and data["mimeType"].startswith("audio/"):
            pcm = base64.b64decode(data["data"])
            size += len(pcm)
            audible |= any(pcm)
    return size, audible


async def check_overlap(socket, opening, correction):
    await socket.send(json.dumps({"setup": {
        "model": "models/realtime-voice",
        "generationConfig": {"responseModalities": ["AUDIO"]},
        "inputAudioTranscription": {},
        "outputAudioTranscription": {},
        "systemInstruction": {"parts": [{"text": (
            "Answer the user's hypothetical meeting request without tools. "
            "If the user corrects any detail, give a short revised answer using the corrected "
            "detail and the earlier details that still apply."
        )}]},
    }}))
    if "setupComplete" not in await receive(socket):
        raise RuntimeError("Gemini Live setup did not complete")

    # The socket must read output while the microphone stream is still open.
    async with asyncio.TaskGroup() as tasks:
        first_input = tasks.create_task(send_audio(socket, opening))
        playback_until = 0.0
        first_audio = False
        while True:
            content = (await receive(socket)).get("serverContent", {})
            size, audible = audio_bytes(content)
            first_audio |= audible
            if size:
                playback_until = max(playback_until, monotonic()) + size / (2 * RATE)
                if first_audio and playback_until - monotonic() >= 0.3:
                    break
            if content.get("turnComplete"):
                raise RuntimeError("The first reply ended before it had enough audio to interrupt")
        # Stop the opening silence before starting the correction on the same input stream.
        if not first_input.done():
            first_input.cancel()
            await asyncio.gather(first_input, return_exceptions=True)
        started = monotonic()
        LOG.info("Friday reply audio buffered; sending the spoken correction")
        tasks.create_task(send_audio(socket, correction))
        interrupted_ms = None
        corrected_input = ""
        corrected_output = ""
        has_audio = False
        while True:
            content = (await receive(socket)).get("serverContent", {})
            if content.get("interrupted") and interrupted_ms is None:
                interrupted_ms = round((monotonic() - started) * 1000)
                LOG.info("Received the playback cutoff signal after %d ms", interrupted_ms)
            transcript = content.get("inputTranscription", {}).get("text", "")
            if transcript:
                LOG.info("Input transcript during correction: %s", transcript)
                corrected_input += transcript
            if interrupted_ms is not None:
                corrected_output += content.get("outputTranscription", {}).get("text", "")
                _, audible = audio_bytes(content)
                has_audio |= audible
                if content.get("turnComplete") and has_audio:
                    break

    if not re.search(r"\bsaturday\b", corrected_input, re.I):
        raise RuntimeError(f"The correction was not transcribed as Saturday: {corrected_input!r}")
    if not re.search(r"\bsaturday\b", corrected_output, re.I) or not re.search(
        r"\blighthouse\b", corrected_output, re.I
    ):
        raise RuntimeError(f"Revised answer lost the corrected day or original place: {corrected_output!r}")
    return interrupted_ms, corrected_output


def sample(path, text):
    if path is None:
        return spoken_pcm(text)
    pcm = path.read_bytes()
    if not pcm or len(pcm) % 2:
        raise ValueError(f"Expected mono 24 kHz signed PCM16 in {path}")
    return pcm + bytes(RATE * 2 * 2)


async def run(base_url, key, opening, correction):
    async with asyncio.timeout(90):
        async with connect(base_url.rstrip("/") + GEMINI_PATH, additional_headers={"x-goog-api-key": key}) as socket:
            return await check_overlap(socket, opening, correction)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("base_url", help="WebSocket origin for the isolated router, e.g. ws://127.0.0.1:18774")
    parser.add_argument("--key-file", type=Path, required=True)
    parser.add_argument("--opening-pcm", type=Path, help="Opening speech as raw mono 24 kHz PCM16")
    parser.add_argument("--correction-pcm", type=Path, help="Correction speech as raw mono 24 kHz PCM16")
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    delay, answer = asyncio.run(run(
        args.base_url, args.key_file.read_text().strip(),
        sample(args.opening_pcm, OPENING), sample(args.correction_pcm, CORRECTION),
    ))
    print(f"Playback cutoff signaled after {delay} ms. Revised spoken answer: {answer}")


if __name__ == "__main__":
    main()
