"""Check Live audio and tools through the official OpenAI Realtime WebSocket client."""

import argparse
import asyncio
import base64
import io
import json
import os
import subprocess
import wave
from array import array
from pathlib import Path
from time import monotonic

from openai import AsyncOpenAI


RATE = 24_000
FRAME_BYTES = RATE * 2 // 50
TOOL = {
    "type": "function",
    "name": "lookup_status",
    "description": "Find the status of a support ticket.",
    "parameters": {
        "type": "object",
        "properties": {"ticket": {"type": "string"}},
        "required": ["ticket"],
        "additionalProperties": False,
    },
}


def spoken_pcm(text: str) -> bytes:
    wav = subprocess.check_output(["espeak-ng", "--stdout", text])
    with wave.open(io.BytesIO(wav), "rb") as source:
        samples = array("h", source.readframes(source.getnframes()))
        source_rate = source.getframerate()
    pcm = array("h", (samples[index * source_rate // RATE]
                      for index in range(len(samples) * RATE // source_rate)))
    return pcm.tobytes() + bytes(RATE * 2 * 2)


def interruption_pcm() -> bytes:
    return spoken_pcm("Stop. I need to interrupt.")


async def send_pcm(connection, pcm: bytes) -> None:
    start = monotonic()
    for index in range(0, len(pcm), FRAME_BYTES):
        await connection.input_audio_buffer.append(audio=base64.b64encode(pcm[index:index + FRAME_BYTES]).decode())
        await asyncio.sleep(max(0, start + (index // FRAME_BYTES + 1) / 50 - monotonic()))


async def next_event(connection):
    event = await connection.recv()
    if event.type == "error":
        raise RuntimeError(f"Realtime error: {event.error.message}")
    return event


async def wait_for(connection, kind):
    while True:
        event = await next_event(connection)
        if event.type == kind:
            return event


async def user_message(connection, text: str) -> None:
    await connection.conversation.item.create(item={
        "type": "message", "role": "user", "content": [{"type": "input_text", "text": text}],
    })


async def check_interruption(connection, pcm: bytes) -> None:
    passage = (
        "Light from the harbor windows fell across the water. A small boat moved slowly past the pier. "
        "On the far shore, the bells rang and the street lamps came on. "
        "The baker unlocked the shop and set fresh bread on the counter. "
        "A cyclist crossed the stone bridge just before the train arrived. "
        "At the station, a traveler checked the clock and packed her coat. "
        "Rain began to fall, and the nearest cafe filled with people. "
        "As the wind calmed, the clouds parted and the moon appeared."
    )
    await user_message(connection, passage)
    await connection.response.create(response={
        "tool_choice": "none",
        "instructions": "Repeat the entire last user message verbatim, with no preamble and no omissions.",
    })
    response = await wait_for(connection, "response.created")
    while True:
        event = await next_event(connection)
        if event.type == "response.output_audio.delta" and any(base64.b64decode(event.delta)):
            break
        if event.type == "response.done":
            raise RuntimeError(f"Opening reply finished without audible data: {event.response.status}")

    async with asyncio.TaskGroup() as group:
        group.create_task(send_pcm(connection, pcm))
        terminal = await wait_for(connection, "response.done")
        details = terminal.response.status_details
        if (terminal.response.id != response.response.id or terminal.response.status != "cancelled"
                or getattr(details, "reason", None) != "turn_detected"):
            raise RuntimeError(f"Speech did not cancel the original reply: {terminal.response.status} ({details})")
        transcript = await wait_for(connection, "conversation.item.input_audio_transcription.completed")
        if not transcript.transcript.strip():
            raise RuntimeError("No transcript for interruption audio")

    print(f"Barge-in cancelled the original audio response. Transcript: {transcript.transcript}", flush=True)


async def check_tool(connection) -> None:
    await user_message(connection, "Use lookup_status to check ticket L-123. Say the status code after the tool returns.")
    await connection.response.create()
    call = None
    while True:
        event = await next_event(connection)
        if event.type == "response.function_call_arguments.done":
            if call is not None:
                raise RuntimeError("Expected exactly one lookup tool call")
            call = event
        if event.type == "response.done":
            if event.response.status != "completed":
                raise RuntimeError(f"Tool request response ended as {event.response.status}")
            break
    if call is None or call.name != TOOL["name"] or json.loads(call.arguments) != {"ticket": "L-123"}:
        raise RuntimeError("No valid lookup_status call for ticket L-123")

    await connection.conversation.item.create(item={
        "type": "function_call_output", "call_id": call.call_id,
        "output": json.dumps({"status_code": 742}),
    })
    await connection.response.create(response={
        "tool_choice": "none", "instructions": "Say the status code from the tool result aloud in one short sentence.",
    })
    heard_audio = False
    transcript = ""
    while True:
        event = await next_event(connection)
        if event.type == "response.output_audio.delta":
            heard_audio |= any(base64.b64decode(event.delta))
        if event.type == "response.output_audio_transcript.done":
            transcript = event.transcript
        if event.type == "response.done":
            if event.response.status != "completed":
                raise RuntimeError(f"Tool recap ended as {event.response.status}")
            break
    known_codes = ("742", "seven four two", "seven hundred forty-two", "seven hundred and forty-two")
    if not heard_audio or not any(code in transcript.lower() for code in known_codes):
        raise RuntimeError(f"Tool result was not spoken: {transcript!r}")
    print(f"Tool arguments, result submission, and spoken recap passed. Transcript: {transcript}", flush=True)


async def run(args) -> None:
    key = args.key_file.read_text().strip() if args.key_file else os.getenv("REALTIME_API_KEY", "")
    if not key:
        raise RuntimeError("Set REALTIME_API_KEY or provide --key-file")
    pcm = interruption_pcm()
    async with AsyncOpenAI(api_key=key, base_url=args.base_url) as client:
        async with client.realtime.connect(model=args.model) as connection:
            async with asyncio.timeout(30):
                await wait_for(connection, "session.created")
                await connection.session.update(session={
                    "type": "realtime",
                    "instructions": "Read requested passages aloud. When asked to check a ticket, call lookup_status.",
                    "output_modalities": ["audio"],
                    "tools": [TOOL],
                    "tool_choice": "auto",
                    "audio": {
                        "input": {
                            "format": {"type": "audio/pcm", "rate": RATE},
                            "transcription": {"model": "whisper-1"},
                            "turn_detection": {
                                "type": "server_vad", "create_response": False, "interrupt_response": True,
                            },
                        },
                        "output": {"format": {"type": "audio/pcm", "rate": RATE}},
                    },
                })
                await wait_for(connection, "session.updated")
                print("Standard Realtime session initialized.", flush=True)
            async with asyncio.timeout(45):
                await check_interruption(connection, pcm)
            async with asyncio.timeout(45):
                await check_tool(connection)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("base_url", help="HTTP(S) base URL ending in /v1")
    parser.add_argument("--model", default="gpt-realtime", help="Model name sent by the client")
    parser.add_argument("--key-file", type=Path, help="Read the API key from this file instead of REALTIME_API_KEY")
    asyncio.run(run(parser.parse_args()))


if __name__ == "__main__":
    main()
