"""Require a client credential for the standard Realtime service."""

import os
import sys
from pathlib import Path
from secrets import compare_digest

from starlette.datastructures import Headers
from starlette.responses import Response

from speech_to_speech.api.openai_realtime import server
from speech_to_speech.cli import main


class RequireRealtimeKey:
    def __init__(self, app, key: str):
        self.app = app
        self.authorization = b"Bearer " + key.encode()

    async def __call__(self, scope, receive, send):
        kind = scope["type"]
        if kind in {"http", "websocket"}:
            supplied = Headers(scope=scope).get("authorization", "").encode("latin-1")
            if not compare_digest(supplied, self.authorization):
                if kind == "websocket":
                    await send({"type": "websocket.close", "code": 1008})
                else:
                    await Response(status_code=401, headers={"WWW-Authenticate": "Bearer"})(scope, receive, send)
                return
        await self.app(scope, receive, send)


def serve():
    if len(sys.argv) == 1:
        sys.argv.extend(["serve", "-f", str(Path(__file__).with_name("realtime.yaml"))])
    credentials = Path(os.environ["CREDENTIALS_DIRECTORY"])
    key = (credentials / "realtime-api-key").read_text().strip()
    if not key:
        raise ValueError("The Realtime API key is empty")

    # The provider key stays separate from the key handed to Realtime clients.
    for filename, variable in (("inference-api-key", "INFERENCE_API_KEY"), ("speech-api-key", "SPEECH_API_KEY")):
        path = credentials / filename
        if path.is_file():
            os.environ[variable] = path.read_text().strip()

    create_app = server.create_app

    def create_authenticated_app(*args, **kwargs):
        app = create_app(*args, **kwargs)
        app.add_middleware(RequireRealtimeKey, key=key)
        return app

    server.create_app = create_authenticated_app
    main()


if __name__ == "__main__":
    serve()
