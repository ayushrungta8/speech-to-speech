# Realtime Voice

Run one voice server in front of **your transcription, inference, and speech
endpoints**. Realtime Voice handles audio sessions, turn-taking, interruptions,
and tool round trips. You choose where the models run, which providers to use,
and which model IDs to send. The backend endpoints can be local or hosted.

One complete setup built on this, with Hindi and English calls, is described in
[docs/speech-pipeline.md](docs/speech-pipeline.md).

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

### Reversible interruptions

Set `REALTIME_REVERSIBLE_INTERRUPTIONS=1` to change what happens when someone
talks over a Gemini Live reply. The reply pauses. It carries on after a short
acknowledgment such as "okay", "mm-hmm" or "haan", or after a noise without
words. Any other words, or 0.9 seconds of continuous speech, stop it, and the
conversation keeps only the part that was played. "Yes" and "okay" still answer
a reply that ends in a question. The server sends speech about 0.2 seconds
ahead of playback, so clients need no changes. The setting is off by default.

Discuss requests playback version 1 in the call setup. The browser reports rendered samples on pause, stop and finish. When the gateway tags audio, Discuss saves only fully acknowledged replies for resume. A partly heard reply is omitted because there are no word timestamps. Older gateways use the previous caption history.

See the [rollout guide](docs/voice-rollout.md) for upgrading both gateway copies and interpreting timing reports.

### Confirm actions before they are sent

Set `REALTIME_CONFIRM_ACTIONS=1` to hold Gemini Live `delegate` calls that would
send, delete, pay, book or otherwise change something. The server reads the
request back word for word and forwards exactly that text only after a clear
"yes" to the whole question. A correction is read back again. Plain questions
and lookups go straight through, and anything unclear is read back. Until it is
confirmed, wording that clearly asks for a change is not sent to the client as a
transcript either, because the client also gives the bot the call transcript.
Asking what failed or why is a question, so it is not held. The setting is off
by default.

### Results from a bot

A client can add `status` to a `delegate` tool response: `done`, `failed`,
`unknown`, `working`, `queued` or worker-confirmed `cancelled`. After `working` or `queued`, it sends the
outcome later as a completed client turn whose text starts with
`[Mochi update]` (`[OpenMausBot]` also works). An unknown outcome is never
spoken as a failure, because retrying could do the action twice. Raw timeout
and busy errors from Mochi versions without `status` are translated the same way.

An update waits until the user has finished and been answered, nothing is
playing, and no action is waiting for a "yes". If that question gets no answer,
the action is dropped after 30 seconds of quiet and the update is spoken. An
update that fails or is cut off in its first second is spoken once more. It
cannot start work by itself. See [docs/job-protocol.md](docs/job-protocol.md)
for stable job IDs, revisions and structured updates.

## Swap an endpoint

Set `INFERENCE_EXTRA_BODY` to a JSON object to add fields to every inference
request, such as OpenRouter's `provider` and `reasoning` settings. Tool code that
a model writes as ordinary text is never spoken.

Change the matching URL and model in `.env`, then restart Realtime Voice.
To change which provider APIs the pipeline uses, copy and edit
[pipeline.yaml](src/realtime_voice/pipeline.yaml) and pass its path to
`realtime-voice -f`. Both call interfaces use this config.
The router supports the engine's endpoint-backed Realtime, vLLM Realtime,
and batch transcription adapters, Chat Completions and Responses for
inference, and OpenAI-compatible speech. Batch transcription gives you
fewer live cues for interruptions than streaming transcription.

If your WebSocket transcription server only returns text when audio is
committed, use [pipeline-whole-turn.yaml](src/realtime_voice/pipeline-whole-turn.yaml)
with its HTTP endpoint instead. The engine commits at every short pause, so
the server would otherwise hear a sentence in separate pieces.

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
- `floor.py` pauses, resumes, or stops a reply when the user talks over it.
- `confirm.py` decides which requests must be read back before they are sent.
- `bot_results.py` turns bot replies and errors into what is actually known.
- `llm_output.py` adds inference settings and keeps tool code out of speech.
- `probes/realtime.py` exercises the OpenAI Realtime WebSocket.
