import asyncio
import base64

import numpy as np
import pytest

from realtime_voice import floor as floor_module
from realtime_voice import gemini_live
from realtime_voice.floor import RATE, Floor, PacedPlayer
from realtime_voice.gemini_live import GeminiSession
from realtime_voice.timing import TimingStats


def pcm(seconds):
    return np.full(int(RATE * seconds), 1000, np.int16).tobytes()


def test_rendered_ack_replaces_clock_estimate_and_stale_acks_are_ignored(monkeypatch):
    async def run():
        sent = []
        now = 10.0
        monkeypatch.setattr(floor_module, "monotonic", lambda: now)

        async def meta_audio(data, meta):
            sent.append(meta)

        async def message(content):
            sent.append(content)

        player = PacedPlayer(None, message, meta_audio)
        player.audio(pcm(1.0), "reply-1")
        player.message({"turnComplete": True})
        task = asyncio.create_task(player.run())
        try:
            await asyncio.sleep(0.05)
            assert sent and sent[0] == {"reply": "reply-1", "start": 0, "samples": RATE // 20}
            assert sent[1]["start"] == RATE // 20
            sent_before_stop = player.sent["reply-1"]
            assert sent_before_stop > RATE // 10

            assert player.ack("reply-1", RATE // 10, "paused")
            assert player.ack("reply-1", RATE // 20, "paused")  # stale, lower
            assert not player.ack("missing", RATE // 10, "paused")
            assert not player.ack("reply-1", -1, "paused")
            assert not player.ack("reply-1", 10, "nonsense")
            player.pause()
            heard = player.flush()
            # Only samples the client actually rendered, never the clock's larger estimate.
            assert heard == {"reply-1": 100}
            assert player.ack("reply-1", RATE, "stopped") is False  # stale after cut-off
        finally:
            task.cancel()
            await asyncio.gather(task, return_exceptions=True)

    asyncio.run(run())


def test_zero_rendered_ack_does_not_invent_heard_text(monkeypatch):
    async def run():
        monkeypatch.setattr(floor_module, "monotonic", lambda: 5.0)
        sent = []

        async def meta_audio(data, meta):
            sent.append(meta)

        async def message(content):
            pass

        player = PacedPlayer(None, message, meta_audio)
        player.audio(pcm(0.5), "item")
        task = asyncio.create_task(player.run())
        try:
            await asyncio.sleep(0.03)
            assert sent and player.sent["item"] > 0
            assert player.ack("item", 0, "paused")
            assert player.flush() == {"item": 0}
        finally:
            task.cancel()
            await asyncio.gather(task, return_exceptions=True)

    asyncio.run(run())


def test_pause_resume_and_yield_controls(monkeypatch):
    async def run():
        sent = []

        async def meta_audio(data, meta):
            sent.append(("audio", meta["start"]))

        async def message(content):
            sent.append(("message", content))

        player = PacedPlayer(None, message, meta_audio)
        cancelled = []
        floor = Floor(player, lambda: False, lambda: cancelled.append(True))
        floor.playback_contract = True
        floor.reply_text = "It opens at nine."
        player.audio(pcm(1.0), "reply")
        task = asyncio.create_task(player.run())
        try:
            await asyncio.sleep(0.05)
            floor.speech_started("t2")
            await asyncio.sleep(0.05)
            assert any(entry == ("message", {"playback": {"action": "pause"}}) for entry in sent)
            assert player.ack("reply", RATE // 10, "paused")
            floor.client_paused()  # already paused by speech_started

            # An acknowledgment resumes the reply and sends the resume control.
            assert floor.transcript("t2", "haan") is False
            await asyncio.sleep(0.05)
            assert not player.paused
            assert any(entry == ("message", {"playback": {"action": "resume"}}) for entry in sent)

            # A correction yields and keeps only the acknowledged rendered samples.
            floor.speech_started("t3")
            await asyncio.sleep(0.02)
            assert floor.transcript("t3", "No, Friday") is True
            await asyncio.sleep(0.02)
            assert floor.heard == {"reply": 100}
            assert cancelled
            assert any(entry == ("message", {"interrupted": True}) for entry in sent)
        finally:
            task.cancel()
            await asyncio.gather(task, return_exceptions=True)
            floor.close()

    asyncio.run(run())


def test_local_pause_without_speech_resumes_after_grace(monkeypatch):
    async def run():
        monkeypatch.setattr(floor_module, "PLAYBACK_PAUSE_GRACE", 0.05)
        sent = []

        async def message(content):
            sent.append(content)

        async def meta_audio(data, meta):
            pass

        player = PacedPlayer(None, message, meta_audio)
        floor = Floor(player, lambda: False, lambda: None)
        floor.playback_contract = True
        player.audio(pcm(1.0), "reply")
        task = asyncio.create_task(player.run())
        try:
            await asyncio.sleep(0.03)
            floor.client_paused()
            assert player.paused
            await asyncio.sleep(0.1)
            assert not player.paused
            assert {"playback": {"action": "resume"}} in sent
        finally:
            task.cancel()
            await asyncio.gather(task, return_exceptions=True)
            floor.close()

    asyncio.run(run())


class Events:
    id = "call-test"

    def __init__(self, events):
        self.stored = list(events)

    async def events(self):
        for event in self.stored:
            yield event


class Socket:
    def __init__(self):
        self.sent = []

    async def send_json(self, message):
        self.sent.append(message)


def test_gateway_protocol_tags_replies_and_accepts_acks_and_timings(monkeypatch):
    async def run():
        monkeypatch.setenv("REALTIME_REVERSIBLE_INTERRUPTIONS", "1")
        bridge = GeminiSession(Events([
            {"type": "response_started", "response_id": "r1"},
            {"type": "audio", "pcm": pcm(0.2)},
            {"type": "response_finished"},
        ]), {"outputAudioTranscription": {}})
        socket = Socket()
        floor = bridge.attach_floor(socket)
        task = asyncio.create_task(floor.player.run())
        try:
            await bridge.receive({"playback": {"version": 1}}, socket)
            await bridge.send_events(socket)
            await asyncio.sleep(0.05)
            audio = [m["serverContent"] for m in socket.sent if "modelTurn" in m.get("serverContent", {})]
            assert audio
            assert audio[0]["playback"] == {"reply": "r1", "start": 0, "samples": RATE // 20}

            await bridge.receive({"playback": {"reply": "r1", "sample": RATE // 10, "state": "paused"}}, socket)
            assert floor.player.acks["r1"] == RATE // 10
            assert floor.player.paused

            await bridge.receive({"playback": {"timing": {
                "outcome": "ok", "gap_ms": 16000, "pcm_wait_ms": 900, "play_delay_ms": 40,
            }}}, socket)
            await bridge.receive({"playback": {"timing": {"outcome": "missing_playback", "waited_ms": 30000}}}, socket)
            assert not bridge.timing.observe_client({"outcome": "ok", "gap_ms": -1})
            snapshot = bridge.timing.snapshot()
            assert snapshot["outcomes"] == {"ok": 1, "missing_playback": 1}
            assert snapshot["gap_ms"]["count"] == 1 and snapshot["gap_ms"]["max"] == 16000
            assert "text" not in str(snapshot).lower()
        finally:
            task.cancel()
            await asyncio.gather(task, return_exceptions=True)
            floor.close()
            if bridge.cancelling is not None:
                bridge.cancelling.cancel()

    asyncio.run(run())


def test_server_timing_breakdown_has_no_content(monkeypatch):
    ticks = iter([0.0, 10.0, 10.6, 11.4, 12.2, 12.3, 12.4])
    monkeypatch.setattr(gemini_live, "monotonic", lambda: next(ticks))

    async def run():
        bridge = GeminiSession(Events([
            {"type": "speech_stopped"},
            {"type": "transcript_completed", "transcript": "secret words"},
            {"type": "response_started", "response_id": "r1"},
            {"type": "output_transcript_delta", "delta": "Answer."},
            {"type": "audio", "pcm": pcm(0.05)},
            {"type": "response_finished"},
        ]), {"inputAudioTranscription": {}, "outputAudioTranscription": {}})
        await bridge.send_events(Socket())
        snapshot = bridge.timing.snapshot()
        assert snapshot["durations"]["pause_to_transcript"]["max"] == 600
        assert snapshot["durations"]["transcript_to_sentence"]["max"] == 800
        assert snapshot["durations"]["sentence_to_pcm"]["max"] == 800
        assert "secret" not in str(snapshot) and "Answer" not in str(snapshot)

    asyncio.run(run())


def test_timing_stats_keeps_slow_and_missing_outcomes():
    stats = TimingStats()
    assert stats.observe_client({"outcome": "ok", "gap_ms": 20000})
    assert stats.observe_client({"outcome": "timeout", "waited_ms": 30000})
    assert stats.observe_client({"outcome": "missing_playback", "waited_ms": 100})
    assert not stats.observe_client({"outcome": "ok", "gap_ms": float("nan")})
    assert not stats.observe_client({"outcome": "ok"})
    assert stats.observe_client({"outcome": "ok", "gap_ms": 5, "transcript": "private"})
    snapshot = stats.snapshot()
    assert snapshot["outcomes"] == {"ok": 2, "timeout": 1, "missing_playback": 1}
    assert "private" not in str(snapshot)
    assert snapshot["gap_ms"]["max"] == 20000


@pytest.mark.parametrize("opt_in", [True, False])
def test_playback_contract_through_websocket(monkeypatch, opt_in):
    from fastapi import FastAPI, WebSocket
    from fastapi.testclient import TestClient
    from starlette.websockets import WebSocketDisconnect

    from realtime_voice.gemini_live import GEMINI_PATH, add_gemini_route

    monkeypatch.setenv("REALTIME_REVERSIBLE_INTERRUPTIONS", "1")
    app = FastAPI()
    count = 0

    @app.websocket("/v1/realtime")
    async def engine(socket: WebSocket):
        nonlocal count
        await socket.accept()
        await socket.send_json({"type": "session.created", "session": {"id": "call-ws"}})
        try:
            while True:
                command = await socket.receive_json()
                kind = command["type"]
                if kind == "session.update":
                    await socket.send_json({"type": "session.updated"})
                elif kind == "response.create":
                    count += 1
                    await socket.send_json({"type": "response.created", "response": {
                        "id": f"r{count}", "metadata": command["response"].get("metadata", {})}})
                    delta = base64.b64encode(b"\x01\x00" * 2400).decode()
                    await socket.send_json({"type": "response.output_audio.delta", "delta": delta})
                    await socket.send_json({"type": "response.done", "response": {"status": "completed"}})
        except WebSocketDisconnect:
            pass

    add_gemini_route(app)
    setup = {"model": "models/realtime-voice"}
    if opt_in:
        setup["playback"] = {"version": 1}
    with TestClient(app) as client, client.websocket_connect(GEMINI_PATH) as socket:
        socket.send_json({"setup": setup})
        assert socket.receive_json() == {"setupComplete": {}}
        socket.send_json({"clientContent": {"turns": [{"role": "user", "parts": [{"text": "hi"}]}], "turnComplete": True}})
        contents = []
        audio = None
        for _ in range(20):
            content = socket.receive_json().get("serverContent", {})
            contents.append(content)
            if content.get("modelTurn") and content.get("playback") and audio is None:
                audio = content
            if content.get("turnComplete"):
                break
        if not opt_in:
            assert audio is None
            assert all("playback" not in content for content in contents)
            return
        assert audio is not None and audio["playback"]["reply"] == "r1"
        assert audio["playback"]["start"] == 0 and audio["playback"]["samples"] == 1200

        socket.send_json({"playback": {"reply": "r1", "sample": 2400, "state": "finished"}})
        socket.send_json({"playback": {"timing": {"outcome": "ok", "gap_ms": 20000}}})
        socket.send_json({"clientContent": {"turns": [{"role": "user", "parts": [{"text": "again"}]}], "turnComplete": True}})
        second = None
        for _ in range(20):
            content = socket.receive_json().get("serverContent", {})
            if content.get("modelTurn") and content.get("playback") and second is None:
                second = content
            if content.get("turnComplete"):
                break
        assert second is not None and second["playback"]["reply"] == "r2"


def test_response_ack_truncates_the_correct_engine_items():
    from realtime_voice.floor import PacedPlayer

    player = PacedPlayer(None, None)
    player.audio(pcm(0.2), "item-a", reply_id="response")
    player.audio(pcm(0.2), "item-b", reply_id="response")
    player.sent["response"] = RATE * 4 // 10
    assert player.ack("response", RATE // 4, "paused")
    assert player.flush() == {"item-b": 50}
