import asyncio

from realtime_voice import filler
from realtime_voice.floor import FILLER, Floor, PacedPlayer


def test_filler_is_not_a_reply_and_is_dropped_when_the_user_speaks():
    async def run():
        player = PacedPlayer(None, None)
        floor = Floor(player, lambda: False, lambda: None)
        floor.filler = filler.Filler(lambda pcm: None, lambda: None)
        player.audio(b"\0\0" * 2400, FILLER)
        assert player.playing and not player.replying and not floor.busy()
        floor.speech_started("turn_1")
        assert not player.queue and not floor.turns and not player.sent
        floor.close()

    asyncio.run(run())


def test_uses_the_final_pick_and_drops_a_stale_guess(monkeypatch):
    async def run(delay, guess):
        async def pick(text, history=()):
            await asyncio.sleep(delay)
            return "Oh no."

        async def nothing(voice=None):
            pass

        monkeypatch.setattr(filler, "pick", pick)
        monkeypatch.setattr(filler, "load_clips", nothing)
        monkeypatch.setattr(filler, "WAIT_SECONDS", 0.05)
        monkeypatch.setitem(filler.clips, "f02", {"Oh no.": b"no", "Haha.": b"ha"})
        said = []
        chooser = filler.Filler(said.append, lambda: None, "f02")
        chooser.guess = guess
        chooser.final("my flight got cancelled and now I am stuck here")
        await asyncio.sleep(0.15)
        return said

    assert asyncio.run(run(0, (0, ""))) == [b"no"]
    assert asyncio.run(run(1, (9, "Haha."))) == [b"ha"]
    assert asyncio.run(run(1, (2, "Haha."))) == []



def test_uses_saved_clips_only_for_a_matching_voice(tmp_path, monkeypatch):
    (tmp_path / "f02").mkdir()
    (tmp_path / "f02" / "ohno.pcm").write_bytes(b"no")
    monkeypatch.setenv("REALTIME_FILLER_DIR", str(tmp_path))
    monkeypatch.setenv("SPEECH_VOICE", "f02")
    assert filler.recorded("f02") == {"Oh no.": b"no"}
    assert filler.recorded("puck") is None
    assert filler.recorded("liora") is None
