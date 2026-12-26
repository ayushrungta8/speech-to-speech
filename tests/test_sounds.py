"""Laughs and sighs reach the voice, never the captions, and nothing else in brackets is spoken."""

import pytest

from realtime_voice import sounds
from realtime_voice.llm_output import NOT_DONE, clean, without_tool_code

JOKE = "Why did it go to therapy? Well, [chuckle] it had too many expenses."


@pytest.fixture(autouse=True)
def on(monkeypatch):
    monkeypatch.setenv("REALTIME_SOUNDS", "1")


def spoken(raw, size):
    base = pytest.importorskip("speech_to_speech.LLM.base_openai_compatible_language_model")
    message = base.AssistantMessage(content=[{"type": "output_text", "text": raw}])
    out = list(without_tool_code(iter([*(base.TextDelta(text=raw[i:i + size]) for i in range(0, len(raw), size)), message])))
    said = "".join(event.text for event in out if isinstance(event, base.TextDelta))
    assert out[-1].content[0].text.split() == said.split()  # The history matches what was said.
    return said


@pytest.mark.parametrize("size", [1, 2, 3, 7, 100])
@pytest.mark.parametrize("raw, said", [
    (JOKE, JOKE),
    ("[sigh] I'm really sorry.", "[sigh] I'm really sorry."),
    ("That's [happy] great, [laugh] truly [chuckle] great.", "That's great, [laugh] truly great."),
    ("Okay [clear throat] then.", "Okay then."),
    ("[Chuckle] Sure.", "[chuckle] Sure."),
])
def test_one_allowed_sound_survives_however_it_is_split(raw, said, size):
    assert spoken(raw, size) == said


@pytest.mark.parametrize("size", [1, 4, 100])
def test_tool_code_is_still_cut(size):
    said = spoken('Well, [chuckle] sure. [{"name": "delegate"}]', size)
    assert said.split() == f"Well, [chuckle] sure. {NOT_DONE}".split()
    assert clean("Let me check. [OpenMausBot: fetching]") == ("Let me check.", True)


def test_off_means_no_sounds(monkeypatch):
    monkeypatch.delenv("REALTIME_SOUNDS")
    assert clean(JOKE) == ("Why did it go to therapy? Well, it had too many expenses.", False)
    assert not sounds.enabled("f02")


def test_only_chatterbox_voices_are_offered_sounds():
    assert sounds.enabled("f02") and sounds.enabled(None) and not sounds.enabled("liora")


def test_captions_show_only_words():
    assert sounds.hidden("Well, [chuckle] it had.") == "Well, it had."
    assert sounds.hidden("[sigh] I'm sorry [laugh].") == "I'm sorry."
    assert sounds.hidden("[laugh]") == ""


def test_the_engine_passes_the_tag_to_the_voice():
    utils = pytest.importorskip("speech_to_speech.LLM.utils")
    assert "[chuckle]" in utils.remove_unspeechable(JOKE)
