"""Expose Gemini Live messages over the shared Realtime speech pipeline."""

import asyncio
import base64
import json
import logging
import os
from collections import deque
from contextlib import suppress
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
from secrets import compare_digest, token_urlsafe
from time import monotonic

import av
from anyio import CancelScope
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
RESUME_GRACE_SECONDS = 15
logger = logging.getLogger(__name__)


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
        self.response_tools = set()
        self.settled_tools = set()
        self.committing_client_turn = False
        self.response_failed = False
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
        if self.modality == "AUDIO" and any(tool["name"] == "delegate" for tool in tools):
            instruction += (
                "\n\nFor ordinary conversation, answer in one short sentence by default. "
                "End once you have answered. For greetings, greet back without adding a question or offer. "
                "Ask a follow-up only when clarification is needed to answer the request. "
                "Before delegating, say briefly what you are checking. For an action, check whether it can be done. "
                "For example, say 'Let me check whether I can book that.' Avoid promising the work or its outcome. "
                "When a final bot result arrives through the delegate tool or an [OpenMausBot] update, "
                "its full text is already in the chat. Say just the main outcome in one short sentence. "
                "If the work was blocked or declined, say so plainly. Use only the reason stated in the result. "
                "If the result says you lack access or an integration, say you could not do it here "
                "without implying that nobody can do it online. "
                "Point to the chat when details are useful. Leave lists, logs and step-by-step detail in chat "
                "unless the user asks to hear them. Treat further chunks of the same result as detail, "
                "and speak only if they change the outcome. Ask for any permission, decision, or clarification "
                "the result requires, and wait for the user's answer."
            )
        if self.modality == "AUDIO" and os.environ.get("S2S_VOICE_ENGLISH_ONLY") == "1":
            instruction += (
                "\n\nThe spoken output language for this session is always English. "
                "This overrides any instruction to match the user's language. "
                "Understand Hindi and Hinglish input and translate any bot result into English before summarizing it. "
                "Use English for greetings, acknowledgments, questions, and final replies."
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
                self.committing_client_turn = True
                for role, text in turns:
                    if role == "user" and text.strip() and not text.lstrip().startswith(OPENMAUS_UPDATE_PREFIX):
                        self.delegated_request = False
                    await self.session.add_text(role, text)
                if complete:
                    if self.active_response:
                        self.client_turns.appendleft(([], True))
                        self.committing_client_turn = False
                        break
                    self.response_requested = True
                    await self.session.respond()
                self.committing_client_turn = False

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
            results = value["functionResponses"]
            if not results:
                raise ValueError("Expected tool responses")
            responses = [response for response in results if response["id"] not in self.settled_tools]
            if not responses:
                return
            ids = [response["id"] for response in responses]
            if len(set(ids)) != len(ids) or not set(ids) <= self.pending_tools:
                raise ValueError("Unknown or duplicate tool response")
            for response in responses:
                await self.session.submit_tool_result(response["id"], json.dumps(response["response"]))
            self.pending_tools.difference_update(ids)
            self.settled_tools.update(ids)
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
                self.response_failed = False
                self.response_tools.clear()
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
                self.response_tools.add(call_id)
                await websocket.send_json({"toolCall": {"functionCalls": [{
                    "id": call_id, "name": event["name"], "args": json.loads(event["arguments"]),
                }]}})
            elif kind == "response_finished":
                self.active_response = False
                if self.response_failed or event.get("response", {}).get("status") == "failed":
                    self.response_requested = False
                    self.resume_after_tools = False
                    self.working_receipt = False
                    self.audio_playback_until = 0
                    self.interrupted = True
                    abandoned_tools = self.response_tools & self.pending_tools
                    self.pending_tools.difference_update(abandoned_tools)
                    self.settled_tools.update(self.response_tools)
                    if abandoned_tools:
                        await websocket.send_json({"toolCallCancellation": {"ids": sorted(abandoned_tools)}})
                    content = {"interrupted": True, "turnComplete": True}
                elif self.resume_after_tools:
                    self.resume_after_tools = False
                    if self.working_receipt and self.response_had_audio:
                        content["turnComplete"] = True
                    else:
                        self.queue_client_turn([], True)
                elif not self.pending_tools:
                    content["turnComplete"] = True
            elif kind == "error":
                if event.get("error", {}).get("type") != "response_failed":
                    raise OSError("Voice pipeline rejected the Live request")
                self.response_failed = True
                self.interrupted = True
            if content:
                await websocket.send_json({"serverContent": content})
            if kind == "response_finished":
                self.client_turn_ready.set()


@dataclass
class DetachedSession:
    handle: bytes
    model: str
    expires: datetime
    resume_by: datetime
    bridge: GeminiSession
    cleanup: asyncio.Task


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
    detached = {}
    active_tokens = set()

    async def discard_later(token, bridge, delay):
        await asyncio.sleep(delay)
        detached.pop(token, None)
        await bridge.session.close()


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
        constrained = websocket.url.path == CONSTRAINED_PATH
        token = websocket.query_params.get("access_token", "") if constrained else ""
        locked = tokens.pop(token, None) if constrained else None
        if constrained and (token in active_tokens or (
            (locked is None or locked[0] <= datetime.now(UTC))
            and token not in detached
        )):
            await websocket.close(code=1008)
            return
        if constrained:
            active_tokens.add(token)
        session = bridge = None
        tasks = set()
        handle = None
        expires = None
        detached_on_close = False
        try:
            await websocket.accept()
            async with asyncio.timeout(10):
                first = await read_message(websocket)
            setup = first.get("setup", {})
            model = setup.get("model")
            if not isinstance(model, str) or not model:
                raise ValueError("The first message must set up a model")
            resumption = setup.get("sessionResumption")
            if resumption is not None and not isinstance(resumption, dict):
                raise ValueError("Invalid resumption settings")
            requested = resumption.get("handle") if resumption is not None else None
            if requested is not None:
                if not constrained or not isinstance(requested, str):
                    raise ValueError("Invalid resumption handle")
                entry = detached.get(token)
                if (entry is None or not compare_digest(entry.handle, requested.encode()) or entry.model != model
                        or entry.resume_by <= datetime.now(UTC) or entry.bridge.session.task.done()):
                    raise ValueError("Invalid resumption handle")
                detached.pop(token)
                entry.cleanup.cancel()
                bridge, expires = entry.bridge, entry.expires
                session = bridge.session
            else:
                if constrained:
                    if locked is None or model != locked[2]["model"]:
                        raise ValueError("Invalid constrained setup")
                    expires, setup = locked[1], locked[2]
                session = await CallSession.open(app.router)
                bridge = GeminiSession(session, setup)
                await bridge.configure(setup)
            await websocket.send_json({"setupComplete": {}})
            if constrained and resumption is not None:
                handle = token_urlsafe(32)
                await websocket.send_json({"sessionResumptionUpdate": {"newHandle": handle, "resumable": True}})
                if requested is not None:
                    await websocket.send_json({"serverContent": {"interrupted": True, "turnComplete": True}})

            async def consume():
                while True:
                    await bridge.receive(await read_message(websocket), websocket)

            tasks = {
                asyncio.create_task(consume()),
                asyncio.create_task(bridge.send_events(websocket)),
                asyncio.create_task(bridge.send_client_turns()),
            }
            remaining = (expires - datetime.now(UTC)).total_seconds() if expires else None
            done, _ = await asyncio.wait(tasks, timeout=remaining, return_when=asyncio.FIRST_COMPLETED)
            if not done:
                logger.info("Gemini Live closing: code=1000 reason=token_expired")
                await websocket.close(code=1000)
            for task in done:
                task.result()
            if done:
                raise OSError("Realtime session closed")
        except WebSocketDisconnect as error:
            logger.info("Gemini Live disconnected: code=%s", error.code)
            detached_on_close = error.code in {1001, 1005, 1006, 1012, 1013}
        except (ValueError, TypeError, KeyError, AttributeError):
            logger.info("Gemini Live closing: code=1008 reason=invalid_message")
            with suppress(WebSocketDisconnect, RuntimeError):
                await websocket.close(code=1008, reason="Invalid or unsupported Gemini Live message")
        except PipelineBusy:
            logger.info("Gemini Live closing: code=1013 reason=pipeline_busy")
            await websocket.close(code=1013, reason="Voice pipeline busy")
        except (OSError, TimeoutError):
            logger.warning("Gemini Live closing: code=1011 reason=pipeline_unavailable")
            with suppress(WebSocketDisconnect, RuntimeError):
                await websocket.close(code=1011, reason="Voice pipeline unavailable")
        finally:
            with CancelScope(shield=True):
                for task in tasks:
                    task.cancel()
                if tasks:
                    await asyncio.gather(*tasks, return_exceptions=True)
                if constrained:
                    active_tokens.discard(token)
                if session is not None:
                    # An in-flight write may already have dispatched a tool or consumed input.
                    # Only retain settled turns, where no client command or tool needs replay.
                    if (detached_on_close and handle and not session.task.done()
                            and not (bridge.active_response or bridge.response_requested
                                     or bridge.pending_tools or bridge.client_turns or bridge.committing_client_turn)):
                        now = datetime.now(UTC)
                        resume_by = min(expires, now + timedelta(seconds=RESUME_GRACE_SECONDS))
                        delay = (resume_by - now).total_seconds()
                        if delay > 0:
                            cleanup = asyncio.create_task(discard_later(token, bridge, delay))
                            detached[token] = DetachedSession(handle.encode(), model, expires, resume_by, bridge, cleanup)
                            session = None
                    if session is not None:
                        await session.close()

    app.add_api_route(TOKEN_PATH, mint, methods=["POST"])
    app.add_api_websocket_route(GEMINI_PATH, live)
    app.add_api_websocket_route(CONSTRAINED_PATH, live)
