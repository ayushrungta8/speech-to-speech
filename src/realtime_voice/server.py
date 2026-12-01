"""Serve the Realtime and GPT-Live interfaces on one listener."""

import argparse
import os
from contextlib import AsyncExitStack, asynccontextmanager
from pathlib import Path
from secrets import compare_digest

from starlette.datastructures import Headers
from starlette.responses import Response

from speech_to_speech.api.openai_realtime import server as engine_server
from speech_to_speech.config import ConfigurationError, load_config, resolve_config
from speech_to_speech.configured_runtime import run_configured_command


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
            supplied = Headers(scope=scope).get("authorization", "").encode("latin-1")
            if not compare_digest(supplied, self.authorization):
                if kind == "websocket":
                    await send({"type": "websocket.close", "code": 1008})
                else:
                    await Response(status_code=401, headers={"WWW-Authenticate": "Bearer"})(scope, receive, send)
                return
        await self.app(scope, receive, send)


class RouteLiveSessions:
    def __init__(self, app, live_app):
        self.app = app
        self.live_app = live_app

    async def __call__(self, scope, receive, send):
        path = scope.get("path", "")
        target = self.live_app if path == "/v1/live/sessions" or path.startswith("/v1/live/sessions/") else self.app
        await target(scope, receive, send)


def configure_live(config, key):
    if __package__:
        from .gpt_live_adapter import app
    else:
        from gpt_live_adapter import app

    listener = config.runtime.get("server", {})
    host = listener.get("host", "0.0.0.0")
    host = {"0.0.0.0": "127.0.0.1", "::": "::1"}.get(host, host)
    if ":" in host:
        host = f"[{host}]"
    app.state.realtime_url = f"ws://{host}:{listener.get('port', 8765)}/v1/realtime"
    app.state.credential_overrides = {"live-token": key, "realtime-token": key}
    app.state.acknowledgment_speech = ()
    app.state.voice_credit = os.environ.get("SPEECH_ATTRIBUTION")
    speech = next(iter(config.pipelines.values())).stages["tts"]
    if speech.backend == "openai":
        settings = speech.settings
        model = settings["openai_tts_model"]
        app.state.acknowledgment_speech = (
            settings["openai_tts_base_url"].rstrip("/") + "/audio/speech",
            settings.get("openai_tts_api_key") or "",
            model,
            settings.get("openai_tts_voice_override") or settings.get("openai_tts_voice"),
            settings["openai_tts_sample_rate"],
        )
    return app


def add_live_routes(app, live_app):
    engine_lifespan = app.router.lifespan_context

    @asynccontextmanager
    async def lifespan(application):
        async with AsyncExitStack() as stack:
            state = await stack.enter_async_context(engine_lifespan(application))
            await stack.enter_async_context(live_app.router.lifespan_context(live_app))
            yield state

    app.router.lifespan_context = lifespan
    app.add_middleware(RouteLiveSessions, live_app=live_app)


def serve():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", nargs="?", choices=("serve",), default="serve")
    parser.add_argument("-f", "--file", type=Path, default=Path(__file__).with_name("realtime.yaml"))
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
        live_app = configure_live(config, key)
    except ConfigurationError as error:
        parser.error(str(error))

    create_app = engine_server.create_app

    def create_authenticated_app(*args, **kwargs):
        app = create_app(*args, **kwargs)
        add_live_routes(app, live_app)
        app.add_middleware(RequireRealtimeKey, key=key)
        return app

    engine_server.create_app = create_authenticated_app
    try:
        run_configured_command("serve", config)
    finally:
        engine_server.create_app = create_app


if __name__ == "__main__":
    serve()
