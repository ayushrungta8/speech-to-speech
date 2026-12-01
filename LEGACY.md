# Legacy gateway and GPU read-aloud

The historical scripts referenced here live in `legacy/`. These instructions apply to the old deployment, not the Realtime Voice quick start.

## OpenMaus-specific call gateway

For OpenMausBot clients using the custom `/v1/live/sessions` interface,
`openmaus_bridge:app` keeps that WebRTC interface and connects to the standard
Realtime service over `REALTIME_URL`. Set the bridge's `realtime-token`
credential to the standard service's client key. OpenMausBot keeps executing
delegated work, while Realtime handles transcription, replies, interruptions,
and speech.

The gateway owns WebRTC audio and an authenticated WebSocket for call events.
Hugging Face Realtime runs Parakeet on the GPU. The gateway sends recognized
turns to the selected voice model and plays replies through one synthesizer
for the whole call.

A model tool call dispatches work to the application and returns a job receipt.
The voice model can answer another caller turn while the job runs. The
application sends the result back with its delegation ID for a spoken update
in the same session. On the OpenRouter path, caller speech can interrupt an
in-flight recap. The gateway retries the result at the next pause if it queued
no recap audio. Application announcements such as approval questions are
spoken as supplied.

Stable Parakeet partials with recognizable words can stop playback before the
final transcript. VAD onsets and noise markers alone leave playback running.

## GPU service

Use Linux with CUDA and Python 3.12. From the repository root, create a GPU
environment and install this checkout. The first run may download the
upstream models. Follow the [upstream setup](https://github.com/huggingface/speech-to-speech/blob/654f62608df2b6514608abca88c999cfc1e86749/README.md) for GPU and model
requirements.

```sh
python3.12 -m venv .venv-gpu
.venv-gpu/bin/python -m pip install -e .
CREDENTIALS_DIRECTORY=/run/credentials/openmaus-gpu \
  .venv-gpu/bin/python examples/openmaus-live/legacy/gpu_api.py serve \
    --host 127.0.0.1 --port 8765 \
    --model_name Qwen/Qwen3.5-2B --llm_device cuda --llm_torch_dtype bfloat16 \
    --llm_gen_max_new_tokens 384 --parakeet_tdt_device cuda \
    --qwen3_tts_ggml_quantization Q8_0 --enable_realtime_transcription true
```

Use an address reachable from the gateway on a trusted network if it runs on
a separate host. Ensure the active environment can load the CUDA and NVIDIA
libraries it installed. This setup uses the upstream Parakeet progressive
transcription code with live transcription enabled by default. The flag in
the command explicitly enables progressive audio release from VAD.

Provision a directory of owner-readable secret files outside the checkout.
The GPU service reads `realtime-token` for Realtime and `live-audio-token` for
`POST /lab/live-speech`. The latter endpoint streams 16 kHz PCM for an active
Realtime session. The GPU service also requires a separate `openmaus-token`
for OpenMaus-compatible read-aloud paths. Keep credential-bearing requests
off public networks and out of reverse-proxy access logs. Read-aloud and
Realtime share the GPU pipeline slots.

## Gateway

From `legacy/`, install the gateway in a separate Python 3.12
environment:

```sh
python3.12 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
export CREDENTIALS_DIRECTORY=/run/credentials/openmaus-gateway
export REALTIME_URL=ws://127.0.0.1:8765/v1/realtime
export LIVE_AUDIO_URL=http://127.0.0.1:8765/lab/live-speech
# Configure one of the model providers below before starting.
.venv/bin/python -m uvicorn gateway:app --host 127.0.0.1 --port 18766
```

The gateway credential directory needs its own client-facing `live-token`
plus the GPU service's `realtime-token` and `live-audio-token`. Use one gateway
worker so call state stays in the same process. For clients outside the media
network, configure an authenticated TURN relay in the optional `ice-servers`
credential file using an array of WebRTC ICE server objects. Serve the call
API and event WebSocket over HTTPS/WSS for remote clients.

In an OpenMaus client, configure the custom Live Calls base URL
(e.g. `https://voice.example.com/v1`), model `hf-speech-to-speech`, and the
gateway's `live-token`. The client creates a call with
`POST /v1/live/sessions` and attaches its event connection at
`/v1/live/sessions/{id}/attach`.

### Voice model provider

- **OpenRouter.** Set `LIVE_MODEL_PROVIDER=openrouter` and provision
  `openrouter-api-key` in the gateway credential directory. The provider
  must have access to `google/gemini-3.1-flash-lite` on Google AI Studio.
- **Luna.** Leave `LIVE_MODEL_PROVIDER` unset and point `LUNA_SOCKET` at the
  relay's Unix socket. Run `luna_subscription.py` under a signed-in account
  whose Codex app-server supports `gpt-6-luna`. The relay starts `codex` from
  `PATH`; set `LUNA_CODEX_BIN` to use a specific executable. The relay expects
  one inherited listening socket at descriptor 3. For example, run the
  following in the example directory as the gateway user, with an absolute
  socket path in a directory writable only by that account:

  ```sh
  export LUNA_SOCKET=/path/to/private/runtime/luna.sock
  systemd-socket-activate --listen="$LUNA_SOCKET" --setenv=LUNA_CODEX_BIN -- \
    "$PWD/.venv/bin/python" "$PWD/luna_subscription.py"
  ```

Both providers receive call instructions, transcripts and any bot result
submitted for speech. Recognition and synthesis run locally.

### Optional Woof Isla voice

With `WOOF_ISLA_DIR` unset, calls use Qwen3-TTS on the GPU. To use
[Underdog Woof](https://underdog.ai/woof), obtain the compatible CPU adapter
and one-voice Isla checkpoint separately from an authorized source. Install
the adapter so the gateway interpreter can import `underdog_cpu.Isla` (for
example, add the parent of `underdog_cpu/` to `PYTHONPATH`). The adapter must
accept the checkpoint directory and return mono 24 kHz floating-point audio
when called with text. Set `WOOF_ISLA_DIR` to the directory containing
`config.json`, `model_int8.safetensors`, and `isla.safetensors`. Keep the vendor
license and notices with the external installation and follow its attribution
and use terms. The gateway emits the Woof credit for Isla calls. The adapter
and checkpoint are external to this example.

## Verification

Run the gateway regression tests from the example directory:

```sh
.venv/bin/python -m unittest discover -v
```

To test the full WebRTC, Realtime, voice-model and synthesis path on your
installation, install `espeak-ng` and run the probe:

```sh
PROBE_KEY_FILE=/run/credentials/openmaus-gateway/live-token \
  .venv/bin/python ../probe.py http://127.0.0.1:18766/v1 --openers --background
```

The probe supplies synthetic speech and fictional results from the application
side of the event connection. It checks a greeting, a delegated request, a
follow-up while the result is withheld, the spoken recap, and a verbatim
approval prompt. For a single utterance you can use `PROBE_WAV` with a mono
16-bit PCM WAV file. `PROBE_IP` optionally restricts the local ICE candidate
address for diagnosing network reachability.
