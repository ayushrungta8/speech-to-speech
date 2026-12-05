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
| Gemini Live | `ws://127.0.0.1:18770/ws/google.ai.generativelanguage.v1beta.GenerativeService.BidiGenerateContent` | `models/realtime-voice` |

Use the contents of `credentials/realtime-api-key` as the Bearer key.
The Gemini route also accepts `x-goog-api-key` or the `key` query parameter.
OpenMausBot’s Gemini flow uses `POST /v1beta/auth_tokens` and the
`BidiGenerateContentConstrained` WebSocket with a single-use token.
Use WSS for remote access. Both interfaces carry audio on the WebSocket.

On Gemini Live, send a `setup` message first and wait for `setupComplete`:

```json
{"setup":{"model":"models/realtime-voice","generationConfig":{"responseModalities":["AUDIO"]},"inputAudioTranscription":{},"outputAudioTranscription":{}}}
```

Send mono signed PCM16 as base64 in
`realtimeInput.audio` with `mimeType: "audio/pcm;rate=16000"`.
Audio comes back in `serverContent.modelTurn.parts[].inlineData` as mono
PCM16 at 24 kHz. The configured pipeline selects the actual model and voice.
The adapter supports audio and text turns, transcription, and function calls.
The pipeline detects speech automatically. Manual activity detection, video,
Google's hosted tools, and session resumption are outside this adapter's scope.

Clients execute tool calls and send results back using the call ID. To smoke
test Realtime with synthetic audio and a fake tool, install `espeak-ng` and run:

```sh
realtime-voice-probe http://127.0.0.1:18770/v1 --key-file credentials/realtime-api-key
```

To test spoken corrections against an isolated Gemini Live router, run this
probe with `espeak-ng`. It starts a Friday meeting request and sends a spoken
correction to Saturday while the first reply is still playing. The probe checks
for a playback interruption and an audible revised answer that keeps the
original meeting location.

```sh
python -m realtime_voice.probes.gemini_overlap ws://127.0.0.1:18774 --key-file credentials/realtime-api-key
```

Use `--opening-pcm` and `--correction-pcm` to substitute recorded or synthesized
speech in raw mono 24 kHz PCM16 format.

## Swap an endpoint

Change the matching URL and model in `.env`, then restart Realtime Voice.
To change which provider APIs the pipeline uses, copy and edit
[pipeline.yaml](src/realtime_voice/pipeline.yaml) and pass its path to
`realtime-voice -f`. Both call interfaces use this config.
The router supports the engine's endpoint-backed Realtime, vLLM Realtime,
and batch transcription adapters, Chat Completions and Responses for
inference, and OpenAI-compatible speech. Batch transcription gives you
fewer live cues for interruptions than streaming transcription.

Realtime Voice keeps speech detection and turn timing on the CPU. Your
endpoints load the transcription, inference, and speech models. The pinned
Hugging Face engine still brings PyTorch and other dependencies at install
time.

Licensed under [Apache-2.0](LICENSE).

## Code map

The Python package lives in [`src/realtime_voice/`](src/realtime_voice).

- `server.py` loads the backend config, authenticates clients, and serves both APIs.
- `realtime_adapter.py` opens an in-process session with the shared Realtime engine.
- `gemini_live.py` translates Gemini Live WebSocket messages to and from that session.
- `probes/realtime.py` exercises the OpenAI Realtime WebSocket.
