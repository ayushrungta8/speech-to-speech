# Realtime Voice

An authenticated, self-hosted voice service. One base URL serves both
OpenAI Realtime and the GPT-Live WebRTC call interface used by OpenMausBot.
The default pipeline listens with Parakeet on CUDA, thinks with Gemini
3.1 Flash-Lite through OpenRouter, and speaks with Woof Isla. It uses the
Hugging Face Speech-to-Speech engine as a pinned dependency.

## Install

From this project directory, use Python 3.12 or later in a virtual environment.
Git is required to install the pinned upstream engine. The default listener
needs a working CUDA runtime. Set `parakeet_tdt_device: cpu` in a copy of
`realtime.yaml` if you are trying it without a GPU.

```sh
python3.12 -m venv .venv
. .venv/bin/activate
python -m pip install .
```

## Run

1. Set up an OpenAI-compatible speech endpoint. For Isla, separately obtain the
   private `underdog_cpu` adapter and the Isla checkpoint. Export
   `WOOF_ISLA_DIR` to the checkpoint directory and make the adapter importable
   via `PYTHONPATH`. With Woof, display
   [Voice by Underdog Woof](https://underdog.ai/woof) in the client.
2. Create a private credential directory. Generate a unique client key, place
   your inference provider key in `inference-api-key`, and put the speech
   server's key in `speech-api-key`. Save keys as plain text in the files with
   owner-only permissions.

   ```sh
   install -d -m 700 ./credentials
   (umask 077; openssl rand -hex 32 > ./credentials/realtime-api-key)
   export CREDENTIALS_DIRECTORY="$PWD/credentials"
   ```

3. If hosting Isla with this package, start it in a separate shell. Point
   `ISLA_API_KEY_FILE` and the Realtime service at the same speech key.

   ```sh
   export ISLA_API_KEY_FILE="$PWD/credentials/speech-api-key"
   uvicorn realtime_voice.isla_api:app --host 127.0.0.1 --port 18769
   ```

4. Load the example settings and start Realtime. Edit `example.env` or export
   your own settings if your providers or ports differ.

   ```sh
   set -a
   . ./example.env
   set +a
   realtime-voice
   ```

The default config ships inside the wheel. To use a modified pipeline, run
`realtime-voice serve -f ./realtime.yaml`. Provider keys can also be supplied
as `INFERENCE_API_KEY` and `SPEECH_API_KEY`. Keep the client key separate.

## Connect and verify

| Client setting | Local example |
| --- | --- |
| API base URL for either interface | `http://127.0.0.1:18770/v1` |
| Realtime WebSocket | `ws://127.0.0.1:18770/v1/realtime` |
| GPT-Live WebRTC setup | `POST http://127.0.0.1:18770/v1/live/sessions` |
| Bearer key | Contents of `credentials/realtime-api-key` |
| Model field | `gpt-realtime` for Realtime clients, `gpt-live-1` for GPT-Live. The server config selects the actual model. |

Use HTTPS/WSS behind an authenticated endpoint for remote access. The default
configuration supports one Live session at a time. The client registers and runs
its own tools, then returns each result using its call ID.
The official OpenAI Python SDK has been tested over Realtime WebSocket. The
GPT-Live route serves WebRTC setup and sideband events for OpenMausBot.

With `espeak-ng` installed, run the smoke test against an idle server:

```sh
realtime-voice-probe http://127.0.0.1:18770/v1 --key-file credentials/realtime-api-key
```

It checks audio, voice interruption, and a synthetic tool round trip with a
spoken result. It makes no real bot requests.

## Swap a backend

| Stage | Configuration |
| --- | --- |
| Listening | Select the STT block in [realtime.yaml](realtime.yaml). To use a remote listener, configure an [STT endpoint](https://github.com/huggingface/speech-to-speech/blob/654f62608df2b6514608abca88c999cfc1e86749/docs/openai-compatible-stt.md). Streaming partials are needed for early speech confirmation. |
| Thinking | Change `INFERENCE_BASE_URL` and `INFERENCE_MODEL` for another Chat Completions provider. Adjust reasoning settings in YAML if needed. The model must support tools for bot handoffs. |
| Speaking | Change `SPEECH_BASE_URL`, `SPEECH_MODEL`, and `SPEECH_VOICE`. Match `openai_tts_sample_rate` to the provider's raw PCM format. |

Restart the service after changing its config. The app keeps the same Realtime
URL and key.

## OpenMausBot bridge

In OpenMausBot, select **Custom** in Call settings and use the same API base
URL and key above with model `gpt-live-1`. If the browser connects from another
network, give the service reachable WebRTC candidates or put TURN relay
credentials in `credentials/ice-servers` as a JSON array of ICE server
objects. Realtime and GPT-Live share the same configured session capacity.

If the WebRTC relay needs to run on a separate host, launch
`uvicorn realtime_voice.openmaus_bridge:app` there. Set `REALTIME_URL` to
the standard service's WebSocket URL and
`BRIDGE_SPEECH_URL` to the Isla `/v1/audio/speech` endpoint for acknowledgments.
The bridge's credential directory needs `live-token` for OpenMausBot,
`realtime-token` for Realtime, `speech-token` for Isla, and optional
`ice-servers` for WebRTC relay configuration. OpenMausBot runs the bot job,
while Realtime handles speech and inference. The spoken handoff uses Gemini's
request-specific acknowledgment.

See [legacy setup](LEGACY.md) for the original gateway and GPU read-aloud
service. This project is licensed under [Apache-2.0](LICENSE). Isla assets are
distributed separately under their own terms.
