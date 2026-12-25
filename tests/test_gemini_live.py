import asyncio
import base64
import json
from datetime import UTC, datetime, timedelta
from threading import Event

import pytest
from fastapi import FastAPI, WebSocket
from fastapi.testclient import TestClient
from starlette.websockets import WebSocketDisconnect

from realtime_voice import gemini_live
from realtime_voice.gemini_live import CONSTRAINED_PATH, GEMINI_PATH, PCM_RATE, TOKEN_PATH, GeminiSession, add_gemini_route
from realtime_voice.probes.gemini_overlap import check_overlap


@pytest.mark.parametrize(
    ("generation_finished", "speech_delay", "expected"),
    [
        (False, 0.0, ["audio", "flush", "cancel", "done"]),
        (True, 0.5, ["audio", "done", "flush"]),
        (True, 2.0, ["audio", "done"]),
    ],
)
def test_gemini_barge_in_during_generation_and_buffered_playback(
    monkeypatch, generation_finished, speech_delay, expected
):
    now = 10.0
    observed = []
    monkeypatch.setattr(gemini_live, "monotonic", lambda: now, raising=False)

    class Engine:
        async def events(self):
            nonlocal now
            yield {"type": "response_started"}
            yield {"type": "audio", "pcm": bytes(2 * PCM_RATE)}
            if generation_finished:
                yield {"type": "response_finished"}
            now += speech_delay
            yield {"type": "speech_started"}
            yield {"type": "speech_started"}
            if not generation_finished:
                yield {"type": "audio", "pcm": b"\x01\x00"}
                yield {"type": "response_finished"}

        async def cancel_response(self):
            observed.append("cancel")

    class Client:
        async def send_json(self, message):
            content = message["serverContent"]
            if "modelTurn" in content:
                observed.append("audio")
            if content.get("interrupted"):
                observed.append("flush")
            if content.get("turnComplete"):
                observed.append("done")

    asyncio.run(GeminiSession(Engine(), {}).send_events(Client()))
    assert observed == expected


def test_gemini_spoken_correction_through_websocket():
    app = FastAPI()
    received = bytearray()

    @app.websocket("/v1/realtime")
    async def engine(socket: WebSocket):
        await socket.accept()
        await socket.send_json({"type": "session.created"})
        audio = base64.b64encode(b"\x01\x00" * (PCM_RATE // 2)).decode()
        try:
            while True:
                command = await socket.receive_json()
                kind = command["type"]
                if kind == "session.update":
                    await socket.send_json({"type": "session.updated"})
                elif kind == "input_audio_buffer.append":
                    received.extend(base64.b64decode(command["audio"]))
                    if received == b"\x01\x00":
                        await socket.send_json({"type": "response.created", "response": {"id": "friday"}})
                        await socket.send_json({"type": "response.output_audio.delta", "delta": audio})
                    elif received == b"\x01\x00\x02\x00":
                        await socket.send_json({"type": "input_audio_buffer.speech_started", "item_id": "correction"})
                elif kind == "response.cancel":
                    await socket.send_json({"type": "response.done"})
                    await socket.send_json({
                        "type": "conversation.item.input_audio_transcription.completed",
                        "transcript": "Actually, Saturday. Same place.",
                    })
                    await socket.send_json({"type": "response.created", "response": {"id": "saturday"}})
                    await socket.send_json({"type": "response.output_audio.delta", "delta": audio})
                    await socket.send_json({
                        "type": "response.output_audio_transcript.delta", "delta": "Saturday at the lighthouse.",
                    })
                    await socket.send_json({"type": "response.done"})
        except WebSocketDisconnect:
            pass

    add_gemini_route(app)

    with TestClient(app) as client, client.websocket_connect(GEMINI_PATH) as websocket:
        class Socket:
            async def send(self, message):
                websocket.send_text(message)

            async def recv(self):
                return await asyncio.to_thread(websocket.receive_text)

        delay, answer = asyncio.run(check_overlap(Socket(), b"\x01\x00", b"\x02\x00"))

    assert delay >= 0
    assert answer == "Saturday at the lighthouse."


def pipeline_app(*, tools=True, transcripts=(), closed=None):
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
                    await socket.send_json({"type": "response.created", "response": {
                        "id": "r1", "metadata": command["response"]["metadata"]}})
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
        finally:
            if closed is not None:
                closed.set()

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

        async def respond(self, ask, texts, tools=True):
            self.commands += [*texts, "respond"]
            self.responses.put_nowait(ask)

        async def events(self):
            for text in ("First", "Second"):
                ask = await self.responses.get()
                yield {"type": "response_started", "response": {"metadata": {"ask": ask}}}
                yield {"type": "text_delta", "delta": text}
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
                assert sum("turnComplete" in event["serverContent"] for event in socket.events) == 2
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


@pytest.mark.parametrize("partial_reply", [False, True])
def test_gemini_failed_spoken_turn_keeps_the_socket(partial_reply):
    app = FastAPI()
    turns = []

    @app.websocket("/v1/realtime")
    async def engine(socket: WebSocket):
        await socket.accept()
        await socket.send_json({"type": "session.created"})
        try:
            while True:
                command = await socket.receive_json()
                if command["type"] == "session.update":
                    await socket.send_json({"type": "session.updated"})
                elif command["type"] == "input_audio_buffer.append":
                    turns.append(command["audio"])
                    await socket.send_json({"type": "response.created", "response": {"id": str(len(turns))}})
                    if len(turns) > 1 or partial_reply:
                        await socket.send_json({"type": "response.output_audio.delta", "delta": "AQACAA=="})
                    if len(turns) == 1:
                        await socket.send_json({"type": "error", "error": {"type": "response_failed"}})
                        await socket.send_json({"type": "response.done", "response": {"status": "failed"}})
                    else:
                        await socket.send_json({"type": "response.done", "response": {"status": "completed"}})
        except WebSocketDisconnect:
            pass

    add_gemini_route(app)
    with TestClient(app) as client, client.websocket_connect(GEMINI_PATH) as socket:
        socket.send_json({"setup": {"model": "models/realtime-voice"}})
        assert socket.receive_json() == {"setupComplete": {}}
        for data in ("AQA=", "AgA="):
            socket.send_json({"realtimeInput": {"audio": {"data": data, "mimeType": "audio/pcm;rate=24000"}}})
            if data == "AgA=" or partial_reply:
                assert socket.receive_json()["serverContent"]["modelTurn"]["parts"][0]["inlineData"]["data"] == "AQACAA=="
            terminal = socket.receive_json()["serverContent"]
            assert terminal["turnComplete"] is True
            assert terminal.get("interrupted", False) is (data == "AQA=")
    assert turns == ["AQA=", "AgA="]


def test_gemini_constrained_resume_keeps_context_and_does_not_repeat_tools():

    app, commands = pipeline_app()
    model = "models/realtime-voice"
    expires = (datetime.now(UTC) + timedelta(minutes=1)).isoformat()
    request = {
        "expireTime": expires, "newSessionExpireTime": expires,
        "bidiGenerateContentSetup": {"model": model},
    }
    with TestClient(app) as client:
        token = client.post(TOKEN_PATH, json=request).json()["name"]
        path = f"{CONSTRAINED_PATH}?access_token={token}"
        with client.websocket_connect(path) as socket:
            socket.send_json({"setup": {"model": model, "sessionResumption": {}}})
            assert socket.receive_json() == {"setupComplete": {}}
            update = socket.receive_json()["sessionResumptionUpdate"]
            assert update["resumable"] is True
            handle = update["newHandle"]
            socket.send_json({"realtimeInput": {"text": "Check the weather"}})
            call = socket.receive_json()["toolCall"]["functionCalls"][0]
            tool_response = {"toolResponse": {"functionResponses": [
                {"id": call["id"], "response": {"temperature": 25}},
            ]}}
            socket.send_json(tool_response)
            assert "modelTurn" in socket.receive_json()["serverContent"]
            assert socket.receive_json() == {"serverContent": {"turnComplete": True}}
            socket.close(1006)

        other_token = client.post(TOKEN_PATH, json=request).json()["name"]
        resume = {"setup": {"model": model, "sessionResumption": {"handle": handle}}}
        with client.websocket_connect(f"{CONSTRAINED_PATH}?access_token={other_token}") as impostor:
            impostor.send_json(resume)
            with pytest.raises(WebSocketDisconnect) as rejected:
                impostor.receive_json()
            assert rejected.value.code == 1008

        with client.websocket_connect(path) as socket:
            socket.send_json(resume)
            assert socket.receive_json() == {"setupComplete": {}}
            assert socket.receive_json()["sessionResumptionUpdate"]["newHandle"] != handle
            assert socket.receive_json()["serverContent"]["turnComplete"] is True
            socket.send_json(tool_response)
            socket.send_json({"realtimeInput": {"text": "Is that warm?"}})
            assert "modelTurn" in socket.receive_json()["serverContent"]
            assert socket.receive_json() == {"serverContent": {"turnComplete": True}}
        with pytest.raises(WebSocketDisconnect):
            with client.websocket_connect(path):
                pytest.fail("A normal hang-up retained the session")

    assert sum(command["type"] == "session.update" for command in commands) == 1
    assert sum(command.get("item", {}).get("type") == "function_call_output" for command in commands) == 1


@pytest.mark.parametrize("outstanding_tool", [False, True])
def test_gemini_does_not_resume_after_grace_or_with_an_outstanding_tool(monkeypatch, outstanding_tool):
    if not outstanding_tool:
        monkeypatch.setattr(gemini_live, "RESUME_GRACE_SECONDS", 0.05)
    engine_closed = Event()
    app, _ = pipeline_app(closed=engine_closed)
    model = "models/realtime-voice"
    expires = (datetime.now(UTC) + timedelta(minutes=1)).isoformat()

    with TestClient(app) as client:
        token = client.post(TOKEN_PATH, json={
            "expireTime": expires, "newSessionExpireTime": expires,
            "bidiGenerateContentSetup": {"model": model},
        }).json()["name"]
        path = f"{CONSTRAINED_PATH}?access_token={token}"
        with client.websocket_connect(path) as socket:
            socket.send_json({"setup": {"model": model, "sessionResumption": {}}})
            assert socket.receive_json() == {"setupComplete": {}}
            handle = socket.receive_json()["sessionResumptionUpdate"]["newHandle"]
            if outstanding_tool:
                socket.send_json({"realtimeInput": {"text": "Check the weather"}})
                assert socket.receive_json()["toolCall"]["functionCalls"][0]["name"] == "weather"
            socket.close(1006)
        assert engine_closed.wait(2)
        with pytest.raises(WebSocketDisconnect) as rejected:
            with client.websocket_connect(path) as socket:
                socket.send_json({"setup": {"model": model, "sessionResumption": {"handle": handle}}})
                socket.receive_json()
        assert rejected.value.code == 1008


@pytest.mark.parametrize("english_only", [False, True])
def test_gemini_keeps_spoken_delegation_brief_and_english_override_opt_in(monkeypatch, english_only):
    if english_only:
        monkeypatch.setenv("S2S_VOICE_ENGLISH_ONLY", "1")
    else:
        monkeypatch.delenv("S2S_VOICE_ENGLISH_ONLY", raising=False)
    app, commands = pipeline_app()
    with TestClient(app) as client, client.websocket_connect(GEMINI_PATH) as socket:
        socket.send_json({"setup": {
            "model": "models/realtime-voice",
            "tools": [{"functionDeclarations": [{"name": "delegate"}]}],
        }})
        assert socket.receive_json() == {"setupComplete": {}}

    instruction = commands[0]["session"]["instructions"]
    assert "Say just the main outcome in one short sentence" in instruction
    assert ("always English" in instruction) is english_only


@pytest.mark.parametrize("problem", ["conversation_already_has_active_response", "function_call_output_pending"])
def test_a_refused_reply_is_asked_for_again_later(monkeypatch, problem):
    monkeypatch.setattr(gemini_live, "RETRY_SECONDS", 0.02)

    async def exercise():
        asked, events = [], asyncio.Queue()

        class Engine:
            async def respond(self, ask, texts, tools=True):
                asked.append((texts, tools))
                if len(asked) == 1:
                    events.put_nowait({"type": "error", "error": {"type": problem, "event_id": ask}})
                    return
                events.put_nowait({"type": "response_started", "response": {"metadata": {"ask": ask}}})
                events.put_nowait({"type": "output_transcript_delta", "delta": "Done."})
                events.put_nowait({"type": "response_finished"})

            async def events(self):
                while True:
                    yield await events.get()

        class Socket:
            async def send_json(self, event):
                if event["serverContent"].get("turnComplete"):
                    finished.set()

        finished = asyncio.Event()
        bridge = GeminiSession(Engine(), {})
        tasks = [asyncio.create_task(bridge.send_events(Socket())), asyncio.create_task(bridge.send_client_turns())]
        try:
            bridge.queue_client_turn([("user", "[Mochi update] Done")], True)
            async with asyncio.timeout(2):
                await finished.wait()
            assert asked == [([("user", "[Mochi update] Done")], False)] * 2
            assert not any(task.done() for task in tasks) and not bridge.updates
        finally:
            for task in tasks:
                task.cancel()
            await asyncio.gather(*tasks, return_exceptions=True)

    asyncio.run(exercise())
