"""Serve the OpenAI Realtime and Gemini Live interfaces on one listener."""

import argparse
import os
from pathlib import Path
from secrets import compare_digest

from starlette.datastructures import Headers, QueryParams
from starlette.responses import Response

from .gemini_live import CONSTRAINED_PATH, GEMINI_PATH, TOKEN_PATH, add_gemini_route


ENDPOINT_BACKENDS = {
    "stt": {"openai", "openai-realtime", "vllm-realtime"},
    "llm": {"chat-completions", "responses-api"},
    "tts": {"openai"},
}


class RequireRealtimeKey:
    def __init__(self, app, key: str):
        self.app = app
        self.authorization = b"Bearer " + key.encode()

    async def __call__(self, scope, receive, send):
        kind = scope["type"]
        if kind in {"http", "websocket"}:
            if kind == "websocket" and scope["path"] == CONSTRAINED_PATH:
                # The constrained route validates and consumes its one-use token.
                await self.app(scope, receive, send)
                return
            headers = Headers(scope=scope)
            supplied = headers.get("authorization", "").encode("latin-1")
            if not supplied and scope["path"] in {GEMINI_PATH, TOKEN_PATH}:
                key = headers.get("x-goog-api-key")
                if not key and kind == "websocket":
                    key = QueryParams(scope["query_string"]).get("key")
                if key:
                    supplied = ("Bearer " + key).encode("utf-8")
            if not compare_digest(supplied, self.authorization):
                if kind == "websocket":
                    await send({"type": "websocket.close", "code": 1008})
                else:
                    await Response(status_code=401, headers={"WWW-Authenticate": "Bearer"})(scope, receive, send)
                return
        await self.app(scope, receive, send)


def serve():
    from speech_to_speech.api.openai_realtime import server as engine_server
    from speech_to_speech.config import ConfigurationError, load_config, resolve_config
    from speech_to_speech.configured_runtime import run_configured_command

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", nargs="?", choices=("serve",), default="serve")
    parser.add_argument("-f", "--file", type=Path, default=Path(__file__).with_name("pipeline.yaml"))
    parser.add_argument("--name", help="Pipeline to serve when the file contains multiple definitions")
    args = parser.parse_args()
    directory = os.environ.get("CREDENTIALS_DIRECTORY")
    if not directory:
        parser.error("Set CREDENTIALS_DIRECTORY to the directory containing realtime-api-key.")
    credentials = Path(directory)
    try:
        key = (credentials / "realtime-api-key").read_text().strip()
    except OSError:
        parser.error("Could not read realtime-api-key from CREDENTIALS_DIRECTORY.")
    if not key:
        parser.error("The Realtime API key is empty.")

    # The provider key stays separate from the key handed to Realtime clients.
    for filename, variable in (
        ("stt-api-key", "STT_API_KEY"), ("inference-api-key", "INFERENCE_API_KEY"), ("speech-api-key", "SPEECH_API_KEY"),
    ):
        path = credentials / filename
        if path.is_file():
            os.environ[variable] = path.read_text().strip()
        else:
            os.environ.setdefault(variable, "")
    os.environ.setdefault("REALTIME_HOST", "127.0.0.1")
    os.environ.setdefault("REALTIME_PORT", "18770")
    os.environ.setdefault("SPEECH_SAMPLE_RATE", "24000")

    try:
        config = resolve_config(load_config(args.file), names=[args.name] if args.name else None, include_client=False)
        if len(config.pipelines) != 1:
            parser.error("Select one pipeline with --name.")
        stages = next(iter(config.pipelines.values())).stages
        for kind, supported in ENDPOINT_BACKENDS.items():
            if stages[kind].backend not in supported:
                parser.error(f"{kind.upper()} must use an endpoint backend: {', '.join(sorted(supported))}.")
        # The inference SDK requires a nonempty value even for unauthenticated servers.
        inference = stages["llm"].settings
        if not inference.get("responses_api_api_key"):
            inference["responses_api_api_key"] = "none"
    except ConfigurationError as error:
        parser.error(str(error))

    create_app = engine_server.create_app

    def create_authenticated_app(*args, **kwargs):
        app = create_app(*args, **kwargs)
        app.router.routes[:] = [route for route in app.router.routes
                                if not getattr(route, "path", "").startswith("/v1/realtime/calls")]
        add_gemini_route(app)
        app.add_middleware(RequireRealtimeKey, key=key)
        return app

    if os.environ.get("REALTIME_LIVEKIT_TURN") == "1":
        from speech_to_speech.VAD import smart_turn

        from .livekit_turn import LiveKitTurnAnalyzer

        smart_turn.SmartTurnAnalyzer = LiveKitTurnAnalyzer
    if os.environ.get("REALTIME_REVERSIBLE_INTERRUPTIONS") == "1":
        from . import floor

        floor.install()
    from . import llm_output

    llm_output.install()

    engine_server.create_app = create_authenticated_app
    try:
        run_configured_command("serve", config)
    finally:
        engine_server.create_app = create_app


if __name__ == "__main__":
    serve()
