# Realtime Voice

Run one voice server in front of **your transcription, inference, and speech
endpoints**. Realtime Voice handles audio sessions, turn-taking, interruptions,
and tool round trips. You choose where the models run, which providers to use,
and which model IDs to send. The backend endpoints can be local or hosted.

## Quick start

Use Python 3.12 or later and Git. Have the three endpoints running before you
start the router.

```sh
python3.12 -m venv .venv
. .venv/bin/activate
python -m pip install .
cp example.env .env
```

Edit `.env` to match your endpoints.

| Stage | What the default config expects | Settings |
| --- | --- | --- |
| Transcription | OpenAI Realtime transcription WebSocket with partial and final transcripts | `STT_BASE_URL`, `STT_MODEL` |
| Inference | OpenAI-compatible Chat Completions with streaming and tool calls | `INFERENCE_BASE_URL`, `INFERENCE_MODEL` |
| Speech | OpenAI-compatible speech synthesis returning raw mono PCM16 | `SPEECH_BASE_URL`, `SPEECH_MODEL`, `SPEECH_VOICE`, `SPEECH_SAMPLE_RATE` |

Provide base URLs up to `/v1`. For example, the inference base URL is
`http://127.0.0.1:8102/v1` if its Chat Completions endpoint is
`http://127.0.0.1:8102/v1/chat/completions`.

Create a private client key. If a backend requires authentication, write its
key to `stt-api-key`, `inference-api-key`, or `speech-api-key` in the same
directory with owner-only permissions. You can instead export
`STT_API_KEY`, `INFERENCE_API_KEY`, or `SPEECH_API_KEY`.
Without an inference key, the upstream SDK sends `Bearer none` as a placeholder
for local servers that do not enforce authentication.

```sh
install -d -m 700 ./credentials
(umask 077; openssl rand -hex 32 > ./credentials/realtime-api-key)
export CREDENTIALS_DIRECTORY="$PWD/credentials"
set -a
. ./.env
set +a
realtime-voice
```

The default listener is `127.0.0.1:18770`. Set `REALTIME_HOST` and
`REALTIME_PORT` to change it. Serve remote clients over HTTPS/WSS.

## Connect a client

Both interfaces share **one base URL, one client key, and one pipeline**. The
default configuration handles one call at a time.

| Client | Route | Model label |
| --- | --- | --- |
| OpenAI Realtime | `ws://127.0.0.1:18770/v1/realtime` | `gpt-realtime` |
| GPT-Live WebRTC, including OpenMausBot Custom | `POST http://127.0.0.1:18770/v1/live/sessions` | `gpt-live-1` |

Use the contents of `credentials/realtime-api-key` as the Bearer key.
For OpenMausBot, set the Custom base URL to `http://127.0.0.1:18770/v1` if
OpenMausBot runs on the same machine. For WebRTC across networks, make media
candidates reachable or supply a TURN relay in `credentials/ice-servers` as
a JSON array of ICE server objects.

Clients execute tool calls and send results back using the call ID. To smoke
test Realtime with synthetic audio and a fake tool, install `espeak-ng` and run:

```sh
realtime-voice-probe http://127.0.0.1:18770/v1 --key-file credentials/realtime-api-key
```

## Swap an endpoint

Change the matching URL and model in `.env`, then restart Realtime Voice.
To change which provider APIs the pipeline uses, copy and edit
[pipeline.yaml](src/realtime_voice/pipeline.yaml) and pass its path to
`realtime-voice -f`. Both call interfaces use this config.
The router supports the engine's endpoint-backed Realtime, vLLM Realtime,
and batch transcription adapters, Chat Completions and Responses for
inference, and OpenAI-compatible speech. Batch transcription gives you
fewer live cues for interruptions than streaming transcription.

If a voice provider requires credit, set `SPEECH_ATTRIBUTION` to its
attribution text. The GPT-Live adapter includes it at call setup.

Realtime Voice keeps speech detection and turn timing on the CPU. Your
endpoints load the transcription, inference, and speech models. The pinned
Hugging Face engine still brings PyTorch and other dependencies at install
time.

Licensed under [Apache-2.0](LICENSE).

## Code map

The Python package lives in [`src/realtime_voice/`](src/realtime_voice).

- `server.py` loads the backend config, authenticates clients, and serves both APIs.
- `realtime_adapter.py` exposes the native Realtime engine to GPT-Live as an in-process call session. It translates Realtime messages into audio, transcripts, and tool events.
- `gpt_live_adapter.py` maps those events to GPT-Live and handles delegation and spoken acknowledgments.
- `gpt_live_webrtc.py` owns GPT-Live WebRTC audio, session setup, and sideband connections. The Hugging Face engine serves OpenAI Realtime WebRTC at `/v1/realtime/calls`.
- `probes/realtime.py` and `probes/gpt_live.py` exercise the two call interfaces.
