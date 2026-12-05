"""Expose Gemini Live messages over the shared Realtime speech pipeline."""

import asyncio
import base64
import json
from collections import deque
from contextlib import suppress
from datetime import UTC, datetime, timedelta
from secrets import token_urlsafe
from time import monotonic

import av
from starlette.requests import Request
from starlette.responses import JSONResponse
from starlette.websockets import WebSocket, WebSocketDisconnect

from .realtime_adapter import PCM_RATE, CallSession, PipelineBusy

GEMINI_PATH = "/ws/google.ai.generativelanguage.v1beta.GenerativeService.BidiGenerateContent"
CONSTRAINED_PATH = GEMINI_PATH + "Constrained"
TOKEN_PATH = "/v1beta/auth_tokens"
OPENMAUS_UPDATE_PREFIX = "[OpenMausBot]"
OPENMAUS_WORKING = "You are working on the request now. Nothing is done until the result comes back; do not guess it."
PLAYBACK_BUFFER_SECONDS = 0.25


def text_parts(content):
    return "\n".join(part["text"] for part in content.get("parts", []))


def function_schema(schema):
    """Translate Gemini's Schema types into JSON Schema."""
    result = dict(schema)
    if isinstance(result.get("type"), str):
        result["type"] = result["type"].lower()
    if "properties" in result:
        result["properties"] = {name: function_schema(value) for name, value in result["properties"].items()}
    if "items" in result:
        result["items"] = function_schema(result["items"])
    if result.pop("nullable", False) and "type" in result:
        result["type"] = [result["type"], "null"]
    return result


class GeminiSession:
    def __init__(self, session, setup):
        self.session = session
        self.input_transcription = "inputAudioTranscription" in setup
        self.output_transcription = "outputAudioTranscription" in setup
        if setup.get("realtimeInputConfig", {}).get("automaticActivityDetection", {}).get("disabled"):
            raise ValueError("Manual activity detection is unsupported")
        self.modality, = setup.get("generationConfig", {}).get("responseModalities", ["AUDIO"])
        if self.modality not in {"AUDIO", "TEXT"}:
            raise ValueError("Only AUDIO or TEXT response modality is supported")
        self.active_response = False
        self.response_requested = False
        self.client_turns = deque()
        self.client_turn_ready = asyncio.Event()
        self.interrupted = False
        self.pending_tools = set()
        self.delegated_request = False
        self.resume_after_tools = False
        self.working_receipt = False
        self.response_had_audio = False
        self.audio_playback_until = 0.0
        self.input_rate = None
        self.resampler = None

    async def configure(self, setup):
        tools = [
            {"type": "function", "name": declaration["name"],
             "description": declaration.get("description", ""),
             "parameters": declaration["parametersJsonSchema"] if "parametersJsonSchema" in declaration
             else function_schema(declaration.get("parameters", {"type": "OBJECT"}))}
            for tool in setup.get("tools", []) for declaration in tool["functionDeclarations"]
        ]
        instruction = setup.get("systemInstruction", {})
        instruction = instruction if isinstance(instruction, str) else text_parts(instruction)
        if self.modality == "AUDIO" and tools:
            instruction += (
                "\n\nFor the first tool call on each new user request, your response must contain both "
                "one short spoken sentence about the specific thing you are about to check or do, and the tool call. Write the sentence first "
                "as normal assistant text, then call the tool in the same response without waiting "
                "for the user. Use your own words, vary them naturally, and avoid promising success. "
                "Never send the initial tool call by itself. "
                "For tool results and further calls for the same request, continue without repeating "
                "the acknowledgment."
            )
        await self.session.configure(
            instruction,
            tools, modality=self.modality.lower(), transcribe=self.input_transcription,
        )

    async def audio(self, blob):
        mime, *options = blob["mimeType"].split(";")
        if mime.strip() != "audio/pcm":
            raise ValueError("Expected raw mono PCM16 audio")
        params = dict(option.strip().split("=", 1) for option in options)
        rate = int(params.get("rate", "16000"))
        pcm = base64.b64decode(blob["data"], validate=True)
        if not 8000 <= rate <= 48000 or len(pcm) % 2:
            raise ValueError("Invalid PCM16 input")
        if not pcm:
            return
        if self.input_rate != rate:
            await self.flush_audio()
            self.input_rate = rate
            self.resampler = av.AudioResampler(format="s16", layout="mono", rate=PCM_RATE) if rate != PCM_RATE else None
        if self.resampler is None:
            await self.session.append_audio(pcm)
            return
        frame = av.AudioFrame(format="s16", layout="mono", samples=len(pcm) // 2)
        frame.sample_rate = rate
        frame.planes[0].update(pcm)
        await self.append_frames(self.resampler.resample(frame))

    async def append_frames(self, frames):
        for frame in frames:
            await self.session.append_audio(bytes(frame.planes[0])[:frame.samples * 2])

    async def flush_audio(self):
        if self.resampler is not None:
            await self.append_frames(self.resampler.resample(None))
        self.input_rate = self.resampler = None

    async def interrupt(self, websocket):
        cancel_generation = self.active_response and not self.interrupted
        if not cancel_generation and monotonic() >= self.audio_playback_until:
            return
        self.audio_playback_until = 0.0
        if cancel_generation:
            self.interrupted = True
        await websocket.send_json({"serverContent": {"interrupted": True}})
        if cancel_generation:
            await self.session.cancel_response()

    def queue_client_turn(self, turns, complete):
        if len(self.client_turns) >= 64:
            raise ValueError("Too many queued Gemini Live turns")
        self.client_turns.append((turns, complete))
        self.client_turn_ready.set()

    async def send_client_turns(self):
        while True:
            await self.client_turn_ready.wait()
            self.client_turn_ready.clear()
            # Reserve the next response before response.created comes back.
            while self.client_turns and not (self.active_response or self.response_requested):
                turns, complete = self.client_turns.popleft()
                for role, text in turns:
                    if role == "user" and text.strip() and not text.lstrip().startswith(OPENMAUS_UPDATE_PREFIX):
                        self.delegated_request = False
                    await self.session.add_text(role, text)
                if complete:
                    if self.active_response:
                        self.client_turns.appendleft(([], True))
                        break
                    self.response_requested = True
                    await self.session.respond()

    async def receive(self, message, websocket):
        kind, value = next(iter(message.items()))
        if kind == "clientContent":
            turns = [
                ({"user": "user", "model": "assistant"}[turn.get("role", "user")], text)
                for turn in value.get("turns", [])
                if (text := text_parts(turn))
            ]
            self.queue_client_turn(turns, value.get("turnComplete", False))
        elif kind == "realtimeInput":
            if "audio" in value:
                await self.audio(value["audio"])
            elif "mediaChunks" in value:
                for blob in value["mediaChunks"]:
                    await self.audio(blob)
            elif "text" in value:
                text = value["text"]
                self.queue_client_turn([("user", text)], True)
            elif value.get("audioStreamEnd"):
                if self.input_rate is not None:
                    await self.flush_audio()
                    # Send silence to let the engine's voice detector close the turn.
                    await self.session.append_audio(bytes(PCM_RATE * 2))
            else:
                raise ValueError("Unsupported realtime input")
        elif kind == "toolResponse":
            responses = value["functionResponses"]
            ids = [response["id"] for response in responses]
            if not ids or len(set(ids)) != len(ids) or not set(ids) <= self.pending_tools:
                raise ValueError("Unknown or duplicate tool response")
            for response in responses:
                await self.session.submit_tool_result(response["id"], json.dumps(response["response"]))
            self.pending_tools.difference_update(ids)
            if not self.pending_tools:
                receipt = responses[0]["response"]
                self.working_receipt = (
                    len(responses) == 1 and isinstance(receipt, dict) and receipt.get("result") == OPENMAUS_WORKING
                )
                if self.active_response or self.response_requested:
                    self.resume_after_tools = True
                elif self.working_receipt and self.response_had_audio:
                    await websocket.send_json({"serverContent": {"turnComplete": True}})
                else:
                    self.queue_client_turn([], True)
        else:
            raise ValueError("Unsupported Gemini Live message")

    async def send_events(self, websocket):
        async for event in self.session.events():
            kind = event["type"]
            content = {}
            if kind == "speech_started":
                await self.interrupt(websocket)
            elif kind == "response_started":
                self.response_requested = False
                self.active_response = True
                self.response_had_audio = False
                self.interrupted = False
            elif kind == "audio" and not self.interrupted:
                self.response_had_audio = True
                # The remote player can still be draining PCM after response.done.
                pcm = event["pcm"]
                self.audio_playback_until = (
                    max(self.audio_playback_until, monotonic() + PLAYBACK_BUFFER_SECONDS)
                    + len(pcm) / (2 * PCM_RATE)
                )
                content["modelTurn"] = {"role": "model", "parts": [{"inlineData": {
                    "mimeType": f"audio/pcm;rate={PCM_RATE}", "data": base64.b64encode(pcm).decode("ascii"),
                }}]}
            elif kind == "text_delta" and not self.interrupted:
                content["modelTurn"] = {"role": "model", "parts": [{"text": event["delta"]}]}
            elif kind == "transcript_completed" and self.input_transcription:
                # Clients append input transcription text. A final transcript may
                # rewrite provisional words, so only send the finalized text.
                final = event.get("transcript", "")
                if final.strip():
                    self.delegated_request = False
                    content["inputTranscription"] = {"text": final}
            elif kind == "output_transcript_delta" and self.output_transcription and not self.interrupted:
                content["outputTranscription"] = {"text": event["delta"]}
            elif kind == "tool_call" and not self.interrupted:
                call_id = event["call_id"]
                if event["name"] == "delegate":
                    if self.delegated_request:
                        # Close the model's tool item locally without starting another
                        # model response. OpenMaus will send the original bot result.
                        await self.session.submit_tool_result(
                            call_id, json.dumps({"status": "already_forwarded"})
                        )
                        continue
                    self.delegated_request = True
                self.pending_tools.add(call_id)
                await websocket.send_json({"toolCall": {"functionCalls": [{
                    "id": call_id, "name": event["name"], "args": json.loads(event["arguments"]),
                }]}})
            elif kind == "response_finished":
                self.active_response = False
                if self.resume_after_tools:
                    self.resume_after_tools = False
                    if self.working_receipt and self.response_had_audio:
                        content["turnComplete"] = True
                    else:
                        self.queue_client_turn([], True)
                elif not self.pending_tools:
                    content["turnComplete"] = True
            elif kind == "error":
                raise OSError("Voice pipeline rejected the Live request")
            if content:
                await websocket.send_json({"serverContent": content})
            if kind == "response_finished":
                self.client_turn_ready.set()


async def read_message(websocket):
    frame = await websocket.receive()
    if frame["type"] == "websocket.disconnect":
        raise WebSocketDisconnect(frame["code"])
    message = json.loads(frame.get("text") if frame.get("text") is not None else frame["bytes"])
    if not isinstance(message, dict) or len(message) != 1 or not isinstance(next(iter(message.values())), dict):
        raise ValueError("Expected one Gemini Live message")
    return message


def add_gemini_route(app):
    tokens = {}

    async def mint(request: Request):
        now = datetime.now(UTC)
        for token, (connect_by, _, _) in list(tokens.items()):
            if connect_by <= now:
                del tokens[token]
        try:
            body = await request.json()
            setup = body["bidiGenerateContentSetup"]
            if not isinstance(setup["model"], str) or not setup["model"] or body.get("uses", 1) != 1:
                raise ValueError
            expires = min(datetime.fromisoformat(body["expireTime"]), now + timedelta(hours=1))
            connect_by = min(datetime.fromisoformat(body["newSessionExpireTime"]), expires, now + timedelta(minutes=1))
            if connect_by <= now:
                raise ValueError
        except (ValueError, KeyError, TypeError, AttributeError):
            return JSONResponse({"error": {"message": "Invalid Live token settings"}}, status_code=400)
        if len(tokens) >= 1024:
            return JSONResponse({"error": {"message": "Too many pending Live tokens"}}, status_code=429)
        token = "auth_tokens/" + token_urlsafe(32)
        tokens[token] = (connect_by, expires, setup)
        return JSONResponse({"name": token})

    async def live(websocket: WebSocket):
        locked = None
        if websocket.url.path == CONSTRAINED_PATH:
            locked = tokens.pop(websocket.query_params.get("access_token"), None)
            if locked is None or locked[0] <= datetime.now(UTC):
                await websocket.close(code=1008)
                return
        await websocket.accept()
        session = None
        tasks = set()
        try:
            async with asyncio.timeout(10):
                first = await read_message(websocket)
            setup = first.get("setup", {})
            if not isinstance(setup.get("model"), str) or not setup["model"]:
                raise ValueError("The first message must set up a model")
            if locked is not None:
                if setup["model"] != locked[2]["model"] or setup.get("sessionResumption", {}).get("handle"):
                    raise ValueError("Invalid constrained setup")
                setup = locked[2]
            session = await CallSession.open(app.router)
            bridge = GeminiSession(session, setup)
            await bridge.configure(setup)
            await websocket.send_json({"setupComplete": {}})

            async def consume():
                while True:
                    await bridge.receive(await read_message(websocket), websocket)

            tasks = {
                asyncio.create_task(consume()),
                asyncio.create_task(bridge.send_events(websocket)),
                asyncio.create_task(bridge.send_client_turns()),
            }
            remaining = (locked[1] - datetime.now(UTC)).total_seconds() if locked else None
            done, _ = await asyncio.wait(tasks, timeout=remaining, return_when=asyncio.FIRST_COMPLETED)
            if not done:
                await websocket.close(code=1000)
            for task in done:
                task.result()
        except WebSocketDisconnect:
            pass
        except (ValueError, TypeError, KeyError, AttributeError):
            with suppress(WebSocketDisconnect, RuntimeError):
                await websocket.close(code=1008, reason="Invalid or unsupported Gemini Live message")
        except PipelineBusy:
            await websocket.close(code=1013, reason="Voice pipeline busy")
        except (OSError, TimeoutError):
            with suppress(WebSocketDisconnect, RuntimeError):
                await websocket.close(code=1011, reason="Voice pipeline unavailable")
        finally:
            for task in tasks:
                task.cancel()
            if tasks:
                await asyncio.gather(*tasks, return_exceptions=True)
            if session is not None:
                await session.close()

    app.add_api_route(TOKEN_PATH, mint, methods=["POST"])
    app.add_api_websocket_route(GEMINI_PATH, live)
    app.add_api_websocket_route(CONSTRAINED_PATH, live)
