"""Offline integration tests for playback-ack based bot transcript persistence."""

import asyncio
import importlib.util
import json
import os
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
DISCUSSION = ROOT / "discussion"
DEPLOY = ROOT / "deploy"
for directory in (DISCUSSION, DEPLOY):
    if str(directory) not in sys.path:
        sys.path.insert(0, str(directory))

TOPIC = "abcdef123456"
PAGE_KEY = "page"
AUDIO = "AQACAA=="  # two int16 samples


@pytest.fixture(scope="module")
def app(tmp_path_factory):
    folder = tmp_path_factory.mktemp("discussion-transcript")
    creds, data = folder / "creds", folder / "data"
    creds.mkdir()
    data.mkdir()
    for name, value in [
        ("openrouter-key", "or"), ("local-key", "local"), ("page-key", PAGE_KEY), ("dictation-key", "dictate"),
    ]:
        (creds / name).write_text(value)
    saved = {key: os.environ.get(key) for key in ("CREDENTIALS_DIRECTORY", "DATA_DIR", "GATEWAY_URL")}
    try:
        os.environ["CREDENTIALS_DIRECTORY"] = str(creds)
        os.environ["DATA_DIR"] = str(data)
        os.environ["GATEWAY_URL"] = "ws://127.0.0.1:1/ws"
        spec = importlib.util.spec_from_file_location("discussion_app_transcript_under_test", DISCUSSION / "app.py")
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
    finally:
        for key, value in saved.items():
            if value is None:
                os.environ.pop(key, None)
            else:
                os.environ[key] = value
    return module


class Browser:
    def __init__(self):
        self.cookies = {"discussion": PAGE_KEY}
        self.headers = {}
        self.incoming = asyncio.Queue()
        self.sent = []
        self.json_sent = []
        self.accepted = asyncio.Event()
        self.closed = None

    async def accept(self):
        self.accepted.set()

    async def receive(self):
        return await self.incoming.get()

    async def send_text(self, text):
        self.sent.append(text)

    async def send_json(self, message):
        self.json_sent.append(message)

    async def close(self, code=1000, reason=None):
        self.closed = (code, reason)

    def feed(self, payload):
        if isinstance(payload, str):
            self.incoming.put_nowait({"type": "websocket.receive", "text": payload})
        elif isinstance(payload, bytes):
            self.incoming.put_nowait({"type": "websocket.receive", "bytes": payload})
        else:
            self.incoming.put_nowait(payload)

    def disconnect(self):
        self.feed({"type": "websocket.disconnect"})


class Gateway:
    def __init__(self):
        self.incoming = asyncio.Queue()
        self.sent = []

    async def __aenter__(self):
        return self

    async def __aexit__(self, *_error):
        pass

    async def send(self, frame):
        self.sent.append(frame)

    def __aiter__(self):
        return self

    async def __anext__(self):
        item = await self.incoming.get()
        if item is None:
            raise StopAsyncIteration
        return json.dumps(item) if isinstance(item, dict) else item

    def feed(self, message):
        self.incoming.put_nowait(message)


async def wait_for(predicate, timeout=2):
    async with asyncio.timeout(timeout):
        while not predicate():
            await asyncio.sleep(0.005)


def write_topic(app):
    file = app.DATA / f"{TOPIC}.json"
    file.write_text(json.dumps({
        "id": TOPIC, "topic": "Topic", "state": "ready", "at": 0,
        "brief": "Brief.", "terms": "Topic term", "transcript": [],
    }))


def transcript(app):
    return json.loads((app.DATA / f"{TOPIC}.json").read_text())["transcript"]


async def start_call(app, monkeypatch, contract=True):
    write_topic(app)
    gateway, browser = Gateway(), Browser()
    monkeypatch.setattr(app.websockets, "connect", lambda *args, **kwargs: gateway)
    task = asyncio.create_task(app.live(browser, TOPIC, voice="tanushree", resume=False, listen="english"))
    await wait_for(lambda: browser.accepted.is_set())
    await wait_for(lambda: len(gateway.sent) >= 1)
    if contract:
        assert json.loads(gateway.sent[0])["setup"]["playback"] == {"version": 1}
    return task, browser, gateway


async def send_browser(browser, gateway, message):
    count = len(gateway.sent)
    browser.feed(json.dumps(message))
    await wait_for(lambda: len(gateway.sent) > count)


async def send_gateway(gateway, browser, message):
    count = len(browser.sent)
    gateway.feed(message)
    await wait_for(lambda: len(browser.sent) > count)


async def finish(task, browser):
    browser.disconnect()
    async with asyncio.timeout(2):
        await task


def caption(text, reply):
    return {"serverContent": {
        "outputTranscription": {"text": text},
        "playback": {"reply": reply},
    }}


def audio(reply, start, samples):
    return {"serverContent": {
        "modelTurn": {"role": "model", "parts": [{"inlineData": {
            "mimeType": "audio/pcm;rate=24000", "data": AUDIO,
        }}]},
        "playback": {"reply": reply, "start": start, "samples": samples},
    }}


def complete(reply):
    return {"serverContent": {"turnComplete": True, "playback": {"reply": reply, "complete": True}}}


def test_proxy_drops_queued_reply_when_interrupted(app, monkeypatch):
    async def run():
        task, browser, gateway = await start_call(app, monkeypatch)
        await send_gateway(gateway, browser, caption("Unheard answer.", "r1"))
        await send_gateway(gateway, browser, audio("r1", 0, 2400))
        await send_gateway(gateway, browser, {"serverContent": {"interrupted": True}})
        await send_browser(browser, gateway, {"playback": {"reply": "r1", "sample": 0, "state": "stopped"}})
        await send_gateway(gateway, browser, complete("r1"))
        await finish(task, browser)
        assert transcript(app) == []

    asyncio.run(run())


def test_proxy_drops_queued_reply_on_disconnect_without_full_ack(app, monkeypatch):
    async def run():
        task, browser, gateway = await start_call(app, monkeypatch)
        await send_gateway(gateway, browser, caption("Still queued.", "r1"))
        await send_gateway(gateway, browser, audio("r1", 0, 2400))
        await send_gateway(gateway, browser, complete("r1"))
        await send_browser(browser, gateway, {"playback": {"reply": "r1", "sample": 1000, "state": "paused"}})
        await finish(task, browser)
        assert transcript(app) == []

    asyncio.run(run())


def test_proxy_saves_completed_acknowledged_replies(app, monkeypatch):
    async def run():
        task, browser, gateway = await start_call(app, monkeypatch)
        await send_gateway(gateway, browser, caption("First part. ", "r1"))
        await send_gateway(gateway, browser, caption("Second part.", "r1"))
        await send_gateway(gateway, browser, audio("r1", 0, 1200))
        await send_gateway(gateway, browser, audio("r1", 1200, 1200))
        await send_gateway(gateway, browser, complete("r1"))
        await send_browser(browser, gateway, {"playback": {"reply": "r1", "sample": 2400, "state": "finished"}})
        assert [turn["text"] for turn in transcript(app)] == ["First part. Second part."]

        # A finished acknowledgment is enough even if its completion frame comes later.
        await send_gateway(gateway, browser, caption("Later reply.", "r2"))
        await send_gateway(gateway, browser, audio("r2", 0, 2400))
        await send_browser(browser, gateway, {"playback": {"reply": "r2", "sample": 2400, "state": "finished"}})
        assert [turn["text"] for turn in transcript(app)] == ["First part. Second part.", "Later reply."]
        await send_gateway(gateway, browser, complete("r2"))
        assert [turn["text"] for turn in transcript(app)] == ["First part. Second part.", "Later reply."]

        await finish(task, browser)
        assert [turn["text"] for turn in transcript(app)] == ["First part. Second part.", "Later reply."]

    asyncio.run(run())


def test_proxy_keeps_legacy_transcript_without_playback_contract(app, monkeypatch):
    async def run():
        task, browser, gateway = await start_call(app, monkeypatch, contract=False)
        await send_gateway(gateway, browser, {"serverContent": {"outputTranscription": {"text": "Legacy answer."}}})
        await send_gateway(gateway, browser, {"serverContent": {"turnComplete": True}})
        assert [turn["text"] for turn in transcript(app)] == ["Legacy answer."]
        await send_gateway(gateway, browser, {"serverContent": {"outputTranscription": {"text": "Disconnected words."}}})
        await finish(task, browser)
        assert [turn["text"] for turn in transcript(app)] == ["Legacy answer.", "Disconnected words."]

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


def test_gateway_playback_contract_tags_captions_and_completion():
    from realtime_voice.gemini_live import GeminiSession

    async def run(with_contract):
        bridge = GeminiSession(Events([
            {"type": "response_started", "response_id": "r1"},
            {"type": "output_transcript_delta", "delta": "Hello."},
            {"type": "audio", "item_id": "item-distinct", "pcm": b"\x01\x00" * 100},
            {"type": "response_finished"},
        ]), {"outputAudioTranscription": {}})
        socket = Socket()
        floor = bridge.attach_floor(socket)
        task = asyncio.create_task(floor.player.run())
        try:
            if with_contract:
                await bridge.receive({"playback": {"version": 1}}, socket)
            await bridge.send_events(socket)
            await asyncio.sleep(0.05)
        finally:
            task.cancel()
            await asyncio.gather(task, return_exceptions=True)
            floor.close()
        contents = [message["serverContent"] for message in socket.sent]
        captions = [content for content in contents if "outputTranscription" in content]
        audio = [content for content in contents if "modelTurn" in content]
        done = [content for content in contents if content.get("turnComplete")]
        assert len(captions) == 1 and len(audio) == 1 and len(done) == 1
        if with_contract:
            assert captions[0]["playback"] == {"reply": "r1"}
            assert audio[0]["playback"]["reply"] == "r1"
            assert done[0]["playback"] == {"reply": "r1", "complete": True}
        else:
            assert "playback" not in captions[0]
            assert "playback" not in audio[0]
            assert "playback" not in done[0]

    asyncio.run(run(True))
    asyncio.run(run(False))
