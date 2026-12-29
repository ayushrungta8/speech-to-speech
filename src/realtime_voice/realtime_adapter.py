"""Use the shared speech pipeline through Hugging Face's Realtime interface."""

import asyncio
import base64
import json

from anyio import BrokenResourceError, EndOfStream, create_memory_object_stream

from . import jobs


PCM_RATE = 24000
CALL_EVENTS = {
    "input_audio_buffer.speech_started": "speech_started",
    "input_audio_buffer.speech_stopped": "speech_stopped",
    "conversation.item.input_audio_transcription.delta": "transcript_delta",
    "conversation.item.input_audio_transcription.completed": "transcript_completed",
    "conversation.item.input_audio_transcription.failed": "transcript_failed",
    "response.created": "response_started",
    "response.output_audio.delta": "audio",
    "response.output_audio_transcript.done": "spoken_transcript",
    "response.function_call_arguments.done": "tool_call",
    "response.output_audio_transcript.delta": "output_transcript_delta",
    "response.output_text.delta": "text_delta",
    "response.done": "response_finished",
    "error": "error",
}


class PipelineBusy(Exception):
    pass


class CallSession:
    """Speak to the native Realtime route in-process through its ASGI interface."""

    def __init__(self, router):
        self.commands, incoming = create_memory_object_stream(16)
        outgoing, self.output = create_memory_object_stream(16)
        self.id = None
        first = True

        async def receive():
            nonlocal first
            if first:
                first = False
                return {"type": "websocket.connect"}
            try:
                return {"type": "websocket.receive", "text": await incoming.receive()}
            except EndOfStream:
                return {"type": "websocket.disconnect", "code": 1000}

        async def send(message):
            if message["type"] == "websocket.send":
                try:
                    await outgoing.send(json.loads(message["text"]))
                except BrokenResourceError as error:
                    raise OSError("Call session closed") from error
            elif message["type"] == "websocket.close":
                outgoing.close()

        async def run():
            scope = {"type": "websocket", "scheme": "ws", "path": "/v1/realtime", "headers": [], "query_string": b""}
            with incoming, outgoing:
                await router(scope, receive, send)

        self.task = asyncio.create_task(run())

    @classmethod
    async def open(cls, router):
        session = cls(router)
        try:
            try:
                async with asyncio.timeout(3):
                    first = await session.output.receive()
            except EndOfStream as error:
                raise OSError("Call session closed during startup") from error
            if first.get("type") != "session.created":
                raise PipelineBusy
            session.id = first.get("session", {}).get("id")
        except (Exception, asyncio.CancelledError):
            await session.close()
            raise
        return session

    async def close(self):
        self.commands.close()
        self.output.close()
        await asyncio.gather(self.task, return_exceptions=True)

    async def _send(self, kind, **fields):
        try:
            await self.commands.send(json.dumps({"type": kind, **fields}))
        except BrokenResourceError as error:
            raise OSError("Call session closed") from error

    async def configure(self, instructions, tools, *, modality, transcribe, voice=None):
        await self._send("session.update", session={
            "type": "realtime", "instructions": instructions,
            "output_modalities": [modality], "tool_choice": "auto", "tools": jobs.decorate_tools(tools),
            "audio": {"input": {"format": {"type": "audio/pcm", "rate": PCM_RATE},
                                "transcription": {"model": "whisper-1"} if transcribe else None,
                                "turn_detection": {"type": "server_vad", "create_response": True,
                                                   "interrupt_response": False}},
                      "output": {"format": {"type": "audio/pcm", "rate": PCM_RATE}, **({"voice": voice} if voice else {})}},
        })
        async with asyncio.timeout(5):
            async for event in self.output:
                if event["type"] == "session.updated":
                    break
                if event["type"] == "error":
                    raise ValueError("Realtime rejected call settings")
            else:
                raise OSError("Call session closed during setup")
    async def add_text(self, role, text):
        await self._send("conversation.item.create", item={
            "type": "message", "role": role,
            "content": [{"type": "input_text" if role == "user" else "output_text", "text": text}],
        })

    async def respond(self, ask="", texts=(), tools=True):
        """Ask for a reply. The engine adds *texts* only if it accepts, and echoes *ask*."""
        response = {"metadata": {"ask": ask}}
        if texts:
            response["input"] = [
                {"type": "message", "id": f"{ask}_{n}", "role": role,
                 "content": [{"type": "input_text" if role == "user" else "output_text", "text": text}]}
                for n, (role, text) in enumerate(texts)]
        if not tools:
            response["tool_choice"] = "none"
        await self._send("response.create", event_id=ask, response=response)

    async def forget(self, item_id):
        await self._send("conversation.item.delete", item_id=item_id)

    async def append_audio(self, pcm):
        await self._send("input_audio_buffer.append", audio=base64.b64encode(pcm).decode())

    async def cancel_response(self):
        await self._send("response.cancel")

    async def submit_tool_result(self, call_id, output):
        await self._send("conversation.item.create", item={
            "type": "function_call_output", "call_id": call_id, "output": output,
        })

    async def events(self):
        async for event in self.output:
            kind = CALL_EVENTS.get(event["type"])
            if kind is None:
                continue
            event["type"] = kind
            if kind == "audio":
                event["pcm"] = base64.b64decode(event.pop("delta"))
            elif kind == "response_started":
                event["response_id"] = event["response"]["id"]
            yield event
