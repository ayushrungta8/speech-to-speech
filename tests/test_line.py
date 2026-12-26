"""Live calls go before dictation on the one shared model."""

import asyncio
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).parents[1] / "deploy"))

from line import Line


def work(done, name, seconds=0.1):
    async def run():
        await asyncio.sleep(seconds)
        done.append(name)
        return name
    return run


def test_a_call_stops_other_work_which_then_starts_again():
    async def run():
        line, done = Line(), []
        slow = asyncio.create_task(line.for_others(work(done, "clean-up", 0.3)))
        await asyncio.sleep(0.05)
        started = asyncio.get_running_loop().time()
        assert await line.for_call(work(done, "call")) == "call"
        assert asyncio.get_running_loop().time() - started < 0.2
        assert await slow == "clean-up"
        assert done == ["call", "clean-up"]
    asyncio.run(run())


def test_other_work_finishes_even_when_calls_keep_coming():
    async def run():
        line, done = Line(), []
        slow = asyncio.create_task(line.for_others(work(done, "clean-up", 0.1)))

        async def talk():
            while not slow.done():
                await line.for_call(work(done, "call", 0.05))
                await asyncio.sleep(0.01)
        async with asyncio.timeout(3):
            await talk()
        assert slow.result() == "clean-up"
    asyncio.run(run())


def test_errors_and_giving_up_free_the_line():
    async def run():
        line, done = Line(), []

        async def broken():
            raise ValueError("no")
        for turn in (line.for_call, line.for_others):
            with pytest.raises(ValueError):
                await turn(broken)
        with pytest.raises(TimeoutError):
            async with asyncio.timeout(0.05):
                await line.for_others(work(done, "too slow", 5))
        waiting = asyncio.create_task(line.for_call(work(done, "gone", 5)))
        await asyncio.sleep(0.02)
        waiting.cancel()
        await asyncio.sleep(0.02)
        async with asyncio.timeout(1):
            assert await line.for_others(work(done, "next", 0.01)) == "next"
        assert done == ["next"]
    asyncio.run(run())
