"""Cumulative discussion memory, source links, topic isolation and proxy relay."""

import asyncio
import importlib.util
import json
import os
import sqlite3
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
DISCUSSION = ROOT / "discussion"
DEPLOY = ROOT / "deploy"
for directory in (DISCUSSION, DEPLOY):
    if str(directory) not in sys.path:
        sys.path.insert(0, str(directory))

import listener_vocab  # noqa: E402
import memory  # noqa: E402

FILLER = "Filler discussion about an unrelated routine detail and another ordinary remark. " * 8
EARLY_CLAIM = "The 2024 trial reduced hospital stays by ten percent."
EARLY_OBJECTION = "But that trial had no control group, so the effect is uncertain."
LATER_CORRECTION = "Actually, correction: the 2024 trial did have a control group and I was wrong earlier."
FINAL_QUESTION = "Which part of that evidence should we examine next?"


def long_topic():
    turns = [
        {"role": "bot", "text": EARLY_CLAIM},
        {"role": "user", "text": EARLY_OBJECTION},
        {"role": "bot", "text": "Let us look at the study design."},
    ]
    for index in range(140):
        turns.append({"role": "user" if index % 2 else "bot", "text": f"{FILLER} point {index}."})
    turns.extend([
        {"role": "user", "text": LATER_CORRECTION},
        {"role": "bot", "text": FINAL_QUESTION},
    ])
    return {
        "id": "abcdef123456",
        "topic": "Hospital trial evidence",
        "state": "ready",
        "brief": "Notes about the hospital trial and its control group.",
        "terms": "hospital, control group, trial",
        "transcript": turns,
        "sources": [{"title": "Trial Paper", "url": "https://example.org/trial"}],
        "research": [{
            "question": "Did the trial have a control group?",
            "text": "The trial had a control group of two hundred patients and reduced hospital stays.",
            "sources": [{"title": "Trial Paper", "url": "https://example.org/trial"}],
        }],
    }


def test_resume_over_60000_characters_keeps_early_objection_and_later_correction():
    topic = long_topic()
    assert sum(len(turn["text"]) for turn in topic["transcript"]) > 60000
    context = memory.resume_context(topic)
    compact = memory.build_memory(topic)

    assert len(compact) <= memory.MAX_MEMORY_CHARS
    assert EARLY_OBJECTION in context
    assert LATER_CORRECTION in context
    assert "https://example.org/trial" in context
    assert "Trial Paper" in context
    assert FINAL_QUESTION in context
    assert "Objections:" in compact and "Corrections:" in compact
    assert "Unanswered questions:" in compact
    assert "Retrieved original exchange around relevant objections and corrections:" in compact
    # The original exchange around the early objection includes neighbouring turns and a later correction.
    retrieved = compact.split("Retrieved original exchange around relevant objections and corrections:", 1)[1]
    assert "[turn 1, You]" in retrieved and "[turn 2, User]" in retrieved
    assert "Let us look at the study design" in retrieved
    assert "[turn 144, User]" in retrieved and "did have a control group" in retrieved
    # Recent verbatim exchange is still bounded and has the latest turn.
    recent = memory.recent_exchange(topic)
    assert len(recent) <= memory.RECENT_CHARS
    assert FINAL_QUESTION in recent
    assert len(context) < len(topic["brief"]) + memory.RECENT_CHARS + memory.MAX_MEMORY_CHARS + 500


def test_old_topic_without_new_fields_resumes_and_isolates_topics():
    old = {
        "id": "111111111111", "topic": "Alpha", "brief": "alpha brief",
        "sources": [{"title": "Alpha Source", "url": "https://alpha.example/paper"}],
        "transcript": [
            {"role": "bot", "text": "Alpha claim about batteries."},
            {"role": "user", "text": "But the battery test ignored cold weather."},
            {"role": "user", "text": "Actually, it did include one cold weather trial."},
            {"role": "bot", "text": "What should we ask about next?"},
        ],
    }
    other = {
        "id": "222222222222", "topic": "Beta", "brief": "beta brief",
        "sources": [{"title": "Beta Source", "url": "https://beta.example/paper"}],
        "transcript": [{"role": "user", "text": "BetaSecret objection, actually a correction."}],
    }
    alpha = memory.build_memory(old)
    beta = memory.build_memory(other)
    assert "battery test ignored cold weather" in alpha
    assert "did include one cold weather trial" in alpha
    assert "https://alpha.example/paper" in alpha
    assert "BetaSecret" not in alpha and "https://beta.example/paper" not in alpha
    assert "Alpha claim" not in beta and "https://alpha.example/paper" not in beta


def test_prepare_preserves_source_links_for_each_note(tmp_path):
    app = _load_app(tmp_path)
    links = {}

    async def fake_chat(prompt, body, timeout=120):
        if "Plan the research" in prompt:
            return json.dumps([f"question {i}" for i in range(8)]), []
        if "Below are research notes" in prompt:
            return "A concise brief.", []
        return "unused", []

    async def fake_search(prompt, results=5, tokens=1200, timeout=60):
        question = prompt.split("Search question:", 1)[1].split("\n", 1)[0].strip()
        link = {"title": f"Source for {question}", "url": f"https://example.org/{question.replace(' ', '-')}"}
        links[question] = link
        return f"Notes for {question}.", [link]

    app.chat = fake_chat
    app.search = fake_search
    topic = {"id": "abcdef123456", "topic": "Topic", "state": "preparing", "at": 0, "transcript": []}
    asyncio.run(app.prepare(topic))
    assert topic["state"] == "ready"
    assert len(topic["research"]) == 8
    assert all(note["sources"] for note in topic["research"])
    for note in topic["research"]:
        assert note["sources"][0] == links[note["question"]]
    assert len(topic["sources"]) == 8

    # The source is carried into the resume text from the stored note link.
    topic["transcript"] = [
        {"role": "bot", "text": "The first question claim is uncertain."},
        {"role": "user", "text": "But question 0's source disagrees."},
    ]
    text = app.setup_message(topic, "tanushree", True, "hinglish")["setup"]["systemInstruction"]["parts"][0]["text"]
    assert links["question 0"]["url"] in text
    assert "short, useful opening sentence" in app.INSTRUCTIONS


def test_browser_custom_playback_events_pass_through_unchanged(tmp_path):
    app = _load_app(tmp_path)
    frames = [
        {"type": "websocket.receive", "text": json.dumps({"playback": {"reply": "r1", "rendered": 12000}})},
        {"type": "websocket.receive", "text": json.dumps({"realtimeInput": {"text": "hello"}})},
        {"type": "websocket.receive", "bytes": b"\x01\x02"},
        {"type": "websocket.disconnect"},
    ]

    class Browser:
        async def receive(self):
            return frames.pop(0)

    class Gateway:
        def __init__(self):
            self.sent = []

        async def send(self, frame):
            self.sent.append(frame)

    gateway = Gateway()
    asyncio.run(app.browser_to_gateway(Browser(), gateway))
    assert gateway.sent == [
        json.dumps({"playback": {"reply": "r1", "rendered": 12000}}),
        json.dumps({"realtimeInput": {"text": "hello"}}),
        b"\x01\x02",
    ]


_APP = None


def _load_app(tmp_path):
    global _APP
    if _APP is not None:
        return _APP
    creds = tmp_path / "creds"
    data = tmp_path / "data"
    creds.mkdir()
    data.mkdir()
    for name, value in [
        ("openrouter-key", "or"), ("local-key", "local"), ("page-key", "page"), ("dictation-key", "dictate"),
    ]:
        (creds / name).write_text(value)
    saved = {key: os.environ.get(key) for key in ("CREDENTIALS_DIRECTORY", "DATA_DIR", "GATEWAY_URL")}
    try:
        os.environ["CREDENTIALS_DIRECTORY"] = str(creds)
        os.environ["DATA_DIR"] = str(data)
        os.environ["GATEWAY_URL"] = "ws://127.0.0.1:1/ws"
        spec = importlib.util.spec_from_file_location("discussion_app_under_test", DISCUSSION / "app.py")
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
    finally:
        for key, value in saved.items():
            if value is None:
                os.environ.pop(key, None)
            else:
                os.environ[key] = value
    _APP = module
    return module


def test_discussion_recent_words_rank_listener_without_leaking_other_sessions(tmp_path, monkeypatch):
    app = _load_app(tmp_path)
    db = tmp_path / "vocab.sqlite"
    with sqlite3.connect(db) as connection:
        connection.execute("CREATE TABLE vocabulary (source TEXT, term TEXT, heard TEXT)")
        rows = [("Kube Cluster", "")]
        rows += [(f"DecoyTerm{i:03d}", "") for i in range(120)]
        connection.executemany("INSERT INTO vocabulary VALUES ('test', ?, ?)", rows)
        connection.execute("CREATE TABLE vocabulary_tombstones (term TEXT)")
    uri = f"file:{db}?mode=ro"

    raw_marker = "ZebraPrivateDetail"
    correction = (
        f"Actually, correction: use Kube Cluster, not {raw_marker}. "
        + "FillerWord " * 200
    )
    topic_a = {
        "id": "abcdef123456", "topic": "Hospital trial", "state": "ready", "brief": "brief",
        "terms": "Hospital trial", "transcript": [
            {"role": "bot", "text": "AssistantOnlyWord should never become a hint."},
            {"role": "user", "text": correction},
        ],
    }
    monkeypatch.setattr(app, "call", {"busy": False, "listen": "english", "terms": "", "recent": ""})
    app.begin_call(topic_a, True, "hinglish")
    app.call["terms"] = topic_a["terms"]
    payload = {}

    class Reply:
        def raise_for_status(self):
            pass

        def json(self):
            return {"text": "ok"}

    class Client:
        async def post(self, url, **kwargs):
            payload.update(url=url, **kwargs)
            return Reply()

    monkeypatch.setattr(app, "client", Client(), raising=False)
    assert asyncio.run(app.transcribe(b"RIFF")) == "ok"
    assert payload["url"] == app.LISTEN
    data = payload["data"]
    assert data["priority"] == "call"
    assert data["prompt"] == "Hospital trial"
    assert "Kube" in data["recent"] and "Cluster" in data["recent"]
    assert raw_marker in data["recent"]
    assert "AssistantOnlyWord" not in data["recent"]
    assert correction not in data["recent"], "only bounded words, not raw transcript text"
    assert len(data["recent"]) <= memory.MAX_RECENT_CHARS
    assert len(data["recent"].split(", ")) <= memory.MAX_RECENT_WORDS
    assert "recent" not in topic_a and "recent" not in topic_a["transcript"][1]

    without_hint = listener_vocab.select_terms(data["prompt"], "", uri)
    with_hint = listener_vocab.select_terms(data["prompt"], "", uri, recent=data["recent"])
    assert "Kube Cluster" not in without_hint
    assert "Kube Cluster" in with_hint
    listener_words = ", ".join(with_hint)
    assert raw_marker not in listener_words and "AssistantOnlyWord" not in listener_words

    topic_b = {
        "id": "222222222222", "topic": "Beta", "state": "ready", "brief": "beta",
        "terms": "Beta", "transcript": [
            {"role": "user", "text": "Actually, correction: BetaSecretWord is different."},
        ],
    }
    app.begin_call(topic_b, False, "english")
    assert app.call["recent"] == "" and topic_b["transcript"] == []
    topic_b["transcript"] = [{"role": "user", "text": "Actually, correction: BetaSecretWord."}]
    app.begin_call(topic_b, True, "english")
    assert "BetaSecretWord" in app.call["recent"]
    assert "Kube Cluster" not in app.call["recent"] and raw_marker not in app.call["recent"]


def test_installers_copy_the_new_modules():
    assert "memory.py" in (DISCUSSION / "install.sh").read_text()
    assert "listener_vocab.py" in (ROOT / "deploy" / "install.sh").read_text()
