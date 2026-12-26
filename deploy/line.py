"""One line for Gemma, who does one thing at a time. Live calls go first."""
import asyncio

GIVE_WAY = 2  # times other work is put off for a call before it simply finishes


class Line:
    def __init__(self):
        self.lock, self.quiet = asyncio.Lock(), asyncio.Event()
        self.quiet.set()
        self.calls, self.other = 0, None

    async def for_call(self, work):
        """Run `work()` as soon as possible, stopping anything that can be done again later."""
        self.calls += 1
        self.quiet.clear()
        if self.other is not None:
            self.other.cancel()
        try:
            async with self.lock:
                return await work()
        finally:
            self.calls -= 1
            if not self.calls:
                self.quiet.set()

    async def for_others(self, work):
        for put_off in range(GIVE_WAY + 1):
            last = put_off == GIVE_WAY
            if not last:
                await self.quiet.wait()
            async with self.lock:
                if self.calls and not last:
                    continue
                task = asyncio.ensure_future(work())
                self.other = None if last else task
                try:
                    await asyncio.wait({task})
                finally:
                    self.other = None
                    # Reached early only when the caller gave up.
                    if not task.done():
                        task.cancel()
                if not task.cancelled():
                    return task.result()
        raise asyncio.CancelledError
