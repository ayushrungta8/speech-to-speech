"""Local listener vocabulary ranking, tombstones and privacy."""

import importlib.util
import os
import sqlite3
import sys
import types
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
DEPLOY = ROOT / "deploy"
if str(DEPLOY) not in sys.path:
    sys.path.insert(0, str(DEPLOY))

import listener_vocab  # noqa: E402


def make_dictionary(path, rows, tombstones=(), simple=False):
    with sqlite3.connect(path) as db:
        if simple:
            db.execute("CREATE TABLE vocabulary (term TEXT)")
            db.executemany("INSERT INTO vocabulary VALUES (?)", ((term,) for term, _ in rows))
        else:
            db.execute("CREATE TABLE vocabulary (source TEXT, term TEXT, heard TEXT)")
            db.executemany("INSERT INTO vocabulary VALUES ('test', ?, ?)", rows)
        db.execute("CREATE TABLE vocabulary_tombstones (term TEXT)")
        db.executemany("INSERT INTO vocabulary_tombstones VALUES (?)", ((term,) for term in tombstones))
    return f"file:{path}?mode=ro"


@pytest.fixture
def dictionary(tmp_path):
    db = tmp_path / "vocabulary.sqlite"
    rows = [("OldCorrection", "old heard")]
    rows += [(f"GenericTerm{i:03d}", "") for i in range(120)]
    rows += [("Kube Cluster", ""), ("RecentCorrection", "recent heard")]
    rows += [("Kubernetes", ""), ("PrivateTombstonedWord", "")]
    return make_dictionary(db, rows, tombstones=["privatetombstonedword"])


def test_topic_is_prioritized_and_personal_dictionary_is_bounded(dictionary):
    before = Path(dictionary.removeprefix("file:").split("?")[0]).read_bytes()
    terms = listener_vocab.select_terms(
        "Kubernetes, Kube runner", "Docker, Nginx, Postgres", dictionary,
    )
    keys = [term.casefold() for term in terms]

    assert terms[:5] == ["Kubernetes", "Kube runner", "Docker", "Nginx", "Postgres"]
    assert keys.count("kubernetes") == 1
    assert "kube cluster" in keys, "a nearby word should be ranked in"
    assert "recentcorrection" in keys, "a recent correction should be ranked in"
    assert "privatetombstonedword" not in keys
    assert len(terms) <= listener_vocab.MAX_TERMS
    assert len(terms) < 40, "the whole personal dictionary must not be sent"
    generic = [key for key in keys if key.startswith("genericterm")]
    assert generic and len(generic) <= listener_vocab.MAX_PERSONAL
    assert keys.index("kubernetes") < keys.index(generic[0])
    # Read-only and private: selecting terms does not change the dictionary file.
    assert Path(dictionary.removeprefix("file:").split("?")[0]).read_bytes() == before


def test_old_schema_and_missing_dictionary_still_work(tmp_path):
    db = tmp_path / "old.sqlite"
    uri = make_dictionary(db, [("Kubernetes", ""), ("OldSavedTerm", ""), ("GoneTerm", "")],
                          tombstones=["goneterm"], simple=True)
    terms = listener_vocab.select_terms("Kubernetes", "Docker", uri)
    assert terms[:2] == ["Kubernetes", "Docker"]
    assert "OldSavedTerm" in terms
    assert "GoneTerm" not in terms
    assert listener_vocab.select_terms("Kubernetes", "Docker", str(tmp_path / "missing.sqlite")) == [
        "Kubernetes", "Docker",
    ]


def test_duplicate_term_keeps_explicit_correction(tmp_path):
    db = tmp_path / "duplicates.sqlite"
    uri = make_dictionary(db, [("CorrectionTerm", "heard fix"), ("CorrectionTerm", "")])
    loaded = listener_vocab.load_vocabulary(uri)
    assert len(loaded) == 1
    assert loaded[0]["term"] == "CorrectionTerm"
    assert loaded[0]["heard"] == "heard fix"


def test_privacy_only_personal_terms_fit_and_empty_context_works(dictionary):
    terms = listener_vocab.select_terms("", "Docker, Nginx", dictionary)
    assert terms[:2] == ["Docker", "Nginx"]
    assert len(terms) <= 2 + listener_vocab.MAX_PERSONAL
    assert "privatetombstonedword" not in [t.casefold() for t in terms]


def _load_listen_api(tmp_path, monkeypatch):
    creds = tmp_path / "creds"
    creds.mkdir()
    (creds / "gemma-key").write_text("key")
    monkeypatch.setenv("CREDENTIALS_DIRECTORY", str(creds))
    monkeypatch.setenv("SILERO", str(tmp_path / "silero.onnx"))

    onnx = types.ModuleType("onnxruntime")

    class SessionOptions:
        intra_op_num_threads = 1

    class InferenceSession:
        def __init__(self, *args, **kwargs):
            pass

    onnx.SessionOptions = SessionOptions
    onnx.InferenceSession = InferenceSession
    monkeypatch.setitem(sys.modules, "onnxruntime", onnx)
    spec = importlib.util.spec_from_file_location("listen_api_under_test", DEPLOY / "listen_api.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_listener_instructions_rank_and_exclude_tombstones(tmp_path, monkeypatch):
    db = tmp_path / "vocab.sqlite"
    rows = [(f"PersonalWord{i}", "") for i in range(90)]
    rows += [("TopicNeighbour", ""), ("DeletedWord", "")]
    uri = make_dictionary(db, rows, tombstones=["deletedword"])
    module = _load_listen_api(tmp_path, monkeypatch)
    monkeypatch.setattr(module, "DICTIONARY", uri)

    prompt = module.instructions("Kubernetes, TopicNeighbour")
    assert "Kubernetes" in prompt and "Docker" in prompt and "Postgres" in prompt
    assert "TopicNeighbour" in prompt and "DeletedWord" not in prompt
    assert prompt.index("Kubernetes") < prompt.index("Docker")
    assert prompt.count("PersonalWord") < 30
    assert prompt.endswith(".")
