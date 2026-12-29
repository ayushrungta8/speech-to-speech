#!/usr/bin/env bash
# Installs the test on the voice server. The voice itself, Maya, comes from deploy/install.sh, which must run first.
# Remove: systemctl disable --now discussion-test discussion-test-voice discussion-test-gemma, then delete those units, the old
# discussion-test-kokoro one, /home/t3-admin/discussion-test and /etc/discussion-test. Normal calls use /etc/discussion-test/local-key
# through Maya's unit, so remove that line from realtime-voice-maya.service too.
set -euo pipefail
D=/home/t3-admin/discussion-test; S="$(cd "$(dirname "$0")" && pwd)"
install -d -o t3-admin -g t3-admin "$D" "$D/data"
install -o t3-admin -g t3-admin -m 644 "$S"/{app.py,index.html,dictate.py,dictate.html,memory.py} "$D/"
# A copy, so that later changes to the live service do not reach the test, or the other way round.
# Existing code and its local config change only with GATEWAY_UPGRADE=1; GATEWAY_ROLLBACK=1 restores .rollback.
fresh=0
if [ ! -e "$D/gateway" ] && [ "${GATEWAY_ROLLBACK:-0}" != 1 ]; then fresh=1; fi
GATEWAY_OWNER=t3-admin:t3-admin GATEWAY_UPGRADE="${GATEWAY_UPGRADE:-0}" GATEWAY_ROLLBACK="${GATEWAY_ROLLBACK:-0}" \
  bash "$S/../scripts/upgrade-gateway.sh" "$S/../src/realtime_voice" "$D/gateway"
if [ "$fresh" = 1 ]; then
  # Nothing here shows words while the user is still speaking, so only finished turns are transcribed.
  # Long turns are cut at a quiet moment, because Gemma hears at most 30 seconds.
  Y="$D/gateway/realtime_voice/pipeline-whole-turn.yaml"
  grep -q '^      chat_size: 500$' "$Y" || sed -i 's/^      stream_batch_sentences: 1$/&\n      chat_size: 500/' "$Y"
  grep -q '^      compact_history: false$' "$Y" || sed -i '/^      chat_size: 500$/a\      compact_history: false' "$Y"
  sed -i 's/options: {device: cpu}/options: {device: cpu, enable_live_transcription: false}/' "$Y"
  grep -q max_window_s "$Y" || sed -i 's/^      openai_stt_timeout: 12$/&\n      openai_stt_max_window_s: 25/' "$Y"
fi
# Gemma hears Hinglish. Its CUDA libraries are copied, so that other lab work cannot remove them.
if [ ! -d "$D/gemma" ]; then
  mv "$D/stt-trial/g" "$D/gemma"
  mv "$D/stt-trial/run" "$D/gemma/run"
  cp -L --reflink=auto /opt/qwen-lab/dory-20261108/runtime/{libcublas.so.12,libcublasLt.so.12,libcudart.so.12} "$D/gemma/run/"
  chown -R t3-admin:t3-admin "$D/gemma"
fi
install -d -m 700 /etc/discussion-test
for key in local-key page-key; do
  [ -f /etc/discussion-test/$key ] || (umask 077; openssl rand -hex 24 > /etc/discussion-test/$key)
done
cat > /etc/systemd/system/discussion-test-voice.service <<U
[Unit]
Description=Discussion test: private copy of Realtime Voice
After=network-online.target discussion-test.service realtime-voice-maya.service realtime-voice-dictation.service
[Service]
User=t3-admin
WorkingDirectory=$D/gateway
EnvironmentFile=/etc/realtime-voice/router.env
EnvironmentFile=/etc/realtime-voice/whole-turn-stt.env
EnvironmentFile=/etc/realtime-voice/maya.env
Environment=REALTIME_LIVEKIT_TURN=1 REALTIME_REVERSIBLE_INTERRUPTIONS=1 REALTIME_SOUNDS=0
LoadCredential=realtime-api-key:/etc/discussion-test/local-key
LoadCredential=inference-api-key:/etc/discussion-test/local-key
LoadCredential=speech-api-key:/etc/discussion-test/local-key
LoadCredential=stt-api-key:/etc/discussion-test/local-key
ExecStart=/usr/bin/bash -c 'export REALTIME_HOST=127.0.0.1 REALTIME_PORT=18791 INFERENCE_BASE_URL=http://127.0.0.1:18792/v1 SPEECH_BASE_URL=http://127.0.0.1:18792/v1 STT_BASE_URL=http://127.0.0.1:18792/v1 INFERENCE_MODEL=discussion S2S_VOICE_ENGLISH_ONLY=0 PYTHONPATH="/home/t3-admin/gemini-voice-preview.ErlqY7:\$PYTHONPATH"; exec /srv/hf-speech-to-speech/.venv/bin/python -m realtime_voice.server -f $D/gateway/realtime_voice/pipeline-whole-turn.yaml'
Restart=on-failure
MemoryMax=2G
[Install]
WantedBy=multi-user.target
U
cat > /etc/systemd/system/discussion-test.service <<U
[Unit]
Description=Discussion test: page, research and calls
After=network-online.target
Wants=discussion-test-voice.service
[Service]
User=t3-admin
WorkingDirectory=$D
Environment=DATA_DIR=$D/data PYTHONDONTWRITEBYTECODE=1
Environment=GATEWAY_URL=ws://127.0.0.1:18791/ws/google.ai.generativelanguage.v1beta.GenerativeService.BidiGenerateContent
LoadCredential=openrouter-key:/etc/openmaus-realtime/inference-api-key
LoadCredential=local-key:/etc/discussion-test/local-key
LoadCredential=page-key:/etc/discussion-test/page-key
LoadCredential=dictation-key:/etc/realtime-voice/shared-dictation-client-token
ExecStart=/usr/bin/bash -c 'exec /srv/hf-speech-to-speech/.venv/bin/python -m uvicorn app:app --host 127.0.0.1 --port 18792 --no-access-log --no-proxy-headers --timeout-graceful-shutdown 3'
Restart=on-failure
[Install]
WantedBy=multi-user.target
U
cat > /etc/systemd/system/discussion-test-gemma.service <<U
[Unit]
Description=Discussion test: Gemma, which writes down speech for every call and for dictation
[Service]
User=t3-admin
WorkingDirectory=$D/gemma
Environment=LD_LIBRARY_PATH=$D/gemma/run
LoadCredential=local-key:/etc/discussion-test/local-key
ExecStart=/usr/bin/bash -c 'exec ./run/llama-server -m gem.gguf --mmproj gem-mm.gguf --host 127.0.0.1 --port 18794 --api-key-file "\$CREDENTIALS_DIRECTORY/local-key" -ngl 99 -c 4096 -np 1 -t 4 --temp 0 --reasoning off --cache-ram 0 --no-ui'
Restart=on-failure
[Install]
WantedBy=multi-user.target
U
systemctl daemon-reload
systemctl enable discussion-test discussion-test-voice discussion-test-gemma
systemctl restart discussion-test-gemma
systemctl reset-failed discussion-test discussion-test-voice 2>/dev/null || true
systemctl restart discussion-test
sleep 3
systemctl restart discussion-test-voice
