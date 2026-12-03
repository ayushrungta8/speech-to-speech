import base64
import json

import pytest
from fastapi import FastAPI, WebSocket
from fastapi.testclient import TestClient
from starlette.websockets import WebSocketDisconnect

from realtime_voice.gemini_live import GEMINI_PATH, add_gemini_route


def pipeline_app(*, tools=True, transcripts=()):
    app = FastAPI()
    commands = []

    @app.websocket("/v1/realtime")
    async def engine(socket: WebSocket):
        await socket.accept()
        await socket.send_json({"type": "session.created"})
        try:
            while True:
                command = await socket.receive_json()
                commands.append(command)
                kind = command["type"]
                if kind == "session.update":
                    await socket.send_json({"type": "session.updated"})
                elif kind == "response.create":
                    await socket.send_json({"type": "response.created", "response": {"id": "r1"}})
                    for event in transcripts:
                        await socket.send_json(event)
                    if tools and not any(c.get("item", {}).get("type") == "function_call_output" for c in commands):
                        await socket.send_json({"type": "response.function_call_arguments.done",
                                                "call_id": "weather-1", "name": "weather", "arguments": "{}"})
                    else:
                        await socket.send_json({"type": "response.output_audio.delta", "delta": "AQACAA=="})
                    await socket.send_json({"type": "response.done"})
        except WebSocketDisconnect:
            pass

    add_gemini_route(app)
    return app, commands


def test_gemini_pcm_and_tool_round_trip():
    app, commands = pipeline_app()
    setup = {"setup": {
        "model": "models/realtime-voice",
        "systemInstruction": {"parts": [{"text": "Be brief."}]},
        "tools": [{"functionDeclarations": [{"name": "weather", "parameters": {"type": "OBJECT"}}]}],
    }}

    with TestClient(app) as client, client.websocket_connect(GEMINI_PATH) as socket:
        socket.send_bytes(json.dumps(setup).encode())
        assert socket.receive_json() == {"setupComplete": {}}
        pcm = base64.b64encode(b"\x01\x00" * 1600).decode()
        socket.send_json({"realtimeInput": {"audio": {"data": pcm, "mimeType": "audio/pcm;rate=16000"}}})
        socket.send_json({"realtimeInput": {"audioStreamEnd": True}})
        socket.send_json({"clientContent": {"turnComplete": True}})
        assert socket.receive_json() == {"toolCall": {"functionCalls": [
            {"id": "weather-1", "name": "weather", "args": {}},
        ]}}
        socket.send_json({"toolResponse": {"functionResponses": [
            {"id": "weather-1", "name": "weather", "response": {"temperature": 25}},
        ]}})
        assert socket.receive_json() == {"serverContent": {"modelTurn": {"role": "model", "parts": [
            {"inlineData": {"mimeType": "audio/pcm;rate=24000", "data": "AQACAA=="}},
        ]}}}
        assert socket.receive_json() == {"serverContent": {"turnComplete": True}}

    instructions = commands[0]["session"]["instructions"]
    assert instructions.startswith("Be brief.\n\n")
    assert "Use your own words, vary them naturally" in instructions
    assert "without repeating the acknowledgment" in instructions
    assert commands[0]["session"]["tools"][0]["parameters"] == {"type": "object"}
    assert commands[0]["session"]["audio"]["input"]["turn_detection"]["type"] == "server_vad"
    assert sum(len(base64.b64decode(c["audio"])) for c in commands if c["type"] == "input_audio_buffer.append") == 4800 + 48000
    assert [json.loads(c["item"]["output"]) for c in commands if c.get("item", {}).get("call_id")] == [{"temperature": 25}]


@pytest.mark.parametrize("final", ["To mota-moti check the fees.", "Toh mota-moti check the fees."])
def test_gemini_sends_final_input_transcript_before_tool_call(final):
    app, _ = pipeline_app(transcripts=[
        {"type": "conversation.item.input_audio_transcription.delta", "item_id": "i1", "delta": "To mota"},
        {"type": "conversation.item.input_audio_transcription.completed", "item_id": "i1", "transcript": final},
    ])
    with TestClient(app) as client, client.websocket_connect(GEMINI_PATH) as socket:
        socket.send_json({"setup": {"model": "models/realtime-voice", "inputAudioTranscription": {}}})
        assert socket.receive_json() == {"setupComplete": {}}
        socket.send_json({"clientContent": {"turnComplete": True}})
        assert socket.receive_json() == {"serverContent": {"inputTranscription": {"text": final}}}
        assert socket.receive_json() == {"toolCall": {"functionCalls": [
            {"id": "weather-1", "name": "weather", "args": {}},
        ]}}


def test_gemini_requires_setup_first():
    app, commands = pipeline_app()
    with TestClient(app) as client, client.websocket_connect(GEMINI_PATH) as socket:
        socket.send_json({"realtimeInput": {"text": "Hello"}})
        with pytest.raises(WebSocketDisconnect) as error:
            socket.receive_json()
        assert error.value.code == 1008
    assert not commands


def test_openmaus_token_is_authenticated_locked_and_single_use():
    from datetime import UTC, datetime, timedelta

    from realtime_voice.gemini_live import CONSTRAINED_PATH, TOKEN_PATH
    from realtime_voice.server import RequireRealtimeKey

    app, commands = pipeline_app()
    app.add_middleware(RequireRealtimeKey, key="test-key")
    expires = (datetime.now(UTC) + timedelta(minutes=1)).isoformat()
    request = {
        "uses": 1, "expireTime": expires, "newSessionExpireTime": expires,
        "bidiGenerateContentSetup": {
            "model": "models/realtime-voice", "systemInstruction": {"parts": [{"text": "Locked."}]},
        },
    }
    with TestClient(app) as client:
        assert client.post(TOKEN_PATH, json=request).status_code == 401
        reply = client.post(TOKEN_PATH, json=request, headers={"x-goog-api-key": "test-key"})
        assert reply.status_code == 200
        query = {"access_token": reply.json()["name"]}
        with client.websocket_connect(CONSTRAINED_PATH, params=query) as socket:
            socket.send_json({"setup": {"model": "models/realtime-voice",
                                        "systemInstruction": {"parts": [{"text": "Override."}]}}})
            assert socket.receive_json() == {"setupComplete": {}}
        with pytest.raises(WebSocketDisconnect):
            with client.websocket_connect(CONSTRAINED_PATH, params=query):
                pytest.fail("A consumed token opened a second connection")
    assert commands[0]["session"]["instructions"] == "Locked."


def test_burst_of_bot_reply_chunks_waits_for_previous_response():
    import asyncio

    from realtime_voice.gemini_live import GeminiSession

    class SpeechSession:
        def __init__(self):
            self.commands = []
            self.responses = asyncio.Queue()

        async def add_text(self, role, text):
            self.commands.append((role, text))

        async def respond(self):
            self.commands.append("respond")
            self.responses.put_nowait(None)

        async def events(self):
            for text in ("First", "Second"):
                await self.responses.get()
                yield {"type": "response_started"}
                assert self.commands[-2:] == [("user", f"[OpenMausBot] {text}"), "respond"]
                assert self.responses.empty()
                yield {"type": "response_finished"}

    class Socket:
        def __init__(self):
            self.events = []

        async def send_json(self, event):
            self.events.append(event)

    async def exercise():
        speech, socket = SpeechSession(), Socket()
        bridge = GeminiSession(speech, {})
        for text in ("[OpenMausBot] First", "[OpenMausBot] Second"):
            await bridge.receive({"clientContent": {
                "turns": [{"role": "user", "parts": [{"text": text}]}], "turnComplete": True,
            }}, socket)
        worker = asyncio.create_task(bridge.send_client_turns())
        try:
            async with asyncio.timeout(1):
                await bridge.send_events(socket)
                assert socket.events == [{"serverContent": {"turnComplete": True}}] * 2
                await bridge.receive({"realtimeInput": {"text": "Follow-up"}}, socket)
                await speech.responses.get()
                assert speech.commands == [
                    ("user", "[OpenMausBot] First"), "respond",
                    ("user", "[OpenMausBot] Second"), "respond",
                    ("user", "Follow-up"), "respond",
                ]
        finally:
            worker.cancel()
            await asyncio.gather(worker, return_exceptions=True)

    asyncio.run(exercise())
