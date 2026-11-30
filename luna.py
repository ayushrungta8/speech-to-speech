"""Client for the local, signed-in Luna trial."""

import asyncio
import json
import os


class LunaSession:
    def __init__(self, instructions: str):
        self.instructions = instructions
        self.reader = self.writer = None
        self.lock = asyncio.Lock()

    async def connect(self):
        if self.writer is None:
            self.reader, self.writer = await asyncio.open_unix_connection(os.environ["LUNA_SOCKET"])
            self.write({"action": "start", "text": self.instructions})
            await self.writer.drain()

    async def warm(self):
        async with self.lock:
            try:
                async with asyncio.timeout(3):
                    await self.connect()
            except (OSError, TimeoutError, KeyError):
                await self.close()

    async def request(self, action: str, text: str, job_id: str, on_delegate=None, on_speech=None, on_first_text=None) -> tuple[str, bool]:
        async with self.lock:
            try:
                async with asyncio.timeout(30):
                    await self.connect()
                    self.write({"action": action, "text": text, "job_id": job_id})
                    await self.writer.drain()
                    delegated = False
                    played = ""
                    while True:
                        reply = json.loads(await self.reader.readline())
                        if reply.get("error"):
                            raise ValueError("Luna session failed")
                        if reply.get("event") == "delegation":
                            delegated = True
                            if on_delegate is not None:
                                on_delegate()
                        elif reply.get("event") == "speech":
                            if on_speech is not None and on_speech(reply["speech"]):
                                played = reply["speech"]
                        elif reply.get("event") == "first_text":
                            if on_first_text is not None:
                                on_first_text()
                        else:
                            speech = reply["speech"]
                            if played:
                                speech = speech[len(played):].lstrip() if not delegated and speech.startswith(played) else ""
                            return speech, delegated
            except (OSError, ValueError, TimeoutError, asyncio.CancelledError):
                await self.close()
                raise

    def write(self, message: dict) -> None:
        self.writer.write((json.dumps(message) + "\n").encode())

    async def close(self) -> None:
        if self.writer is not None:
            writer, self.writer = self.writer, None
            self.reader = None
            writer.close()
            try:
                await writer.wait_closed()
            except OSError:
                pass
