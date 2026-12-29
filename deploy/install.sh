#!/usr/bin/env bash
# Installs the one voice (Maya) and the one listener (Gemma, run by discussion-test-gemma) for every call on the voice server.
# Copy the whole repository there and run this file from it.
# It does not switch anything over: run "voices-use maya" and "listen-use gemma".
set -euo pipefail
D=/home/t3-admin/voice; S="$(cd "$(dirname "$0")" && pwd)"
install -d -o t3-admin -g t3-admin $D $D/fillers
install -o t3-admin -g t3-admin -m 644 "$S"/{speech_api.py,spoken.py,setup.sh,record_fillers.py,listen_api.py,line.py,listener_vocab.py} $D/
[ -d $D/maya ] || runuser -u t3-admin -- bash $D/setup.sh
install -m 755 "$S/voices-use" /usr/local/bin/voices-use
install -m 644 "$S/voice-maya.conf" /usr/local/share/voice-maya.conf
printf 'SPEECH_BASE_URL=http://127.0.0.1:18795/v1\nSPEECH_MODEL=maya\nSPEECH_VOICE=tanushree\nSPEECH_ATTRIBUTION="Maya 2 Native"\n' > /etc/realtime-voice/maya.env
chmod 644 /etc/realtime-voice/maya.env
cat > /etc/systemd/system/realtime-voice-maya.service <<U
[Unit]
Description=Maya 2, the voice of every call
After=network-online.target
ConditionPathExists=!/etc/realtime-voice/old-voices-on
[Service]
User=t3-admin
WorkingDirectory=$D
Environment=HF_HOME=$D/maya/hf HF_HUB_OFFLINE=1 PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=2
LoadCredential=page-key:/etc/discussion-test/local-key
LoadCredential=calls-key:/etc/openmaus-realtime/speech-api-key
ExecStart=/usr/bin/bash -c 'exec $D/maya/v/bin/python -m uvicorn speech_api:app --host 127.0.0.1 --port 18795 --no-access-log'
Restart=always
RestartSec=5
TimeoutStopSec=8
MemoryMax=6G
[Install]
WantedBy=multi-user.target
U
# The earlier voices stay installed, and stay off unless "voices-use old" has set this file.
for s in realtime-voice-liora realtime-voice-chatterbox discussion-test-kokoro; do
  install -d /etc/systemd/system/$s.service.d
  printf '# Off while Maya is the voice. Go back with: sudo voices-use old\n[Unit]\nConditionPathExists=/etc/realtime-voice/old-voices-on\n' > /etc/systemd/system/$s.service.d/90-replaced-by-maya.conf
done
install -m 755 "$S/listen-use" /usr/local/bin/listen-use
install -m 644 "$S/listen-gemma.conf" /usr/local/share/listen-gemma.conf
[ -f $D/silero_vad.onnx ] || install -o t3-admin -g t3-admin -m 644 /srv/hf-speech-to-speech/cache/torch/hub/snakers4_silero-vad_master/src/silero_vad/data/silero_vad.onnx $D/
cat > /etc/systemd/system/realtime-voice-listen.service <<U
[Unit]
Description=Finds the speech in a recording and has Gemma write it down
After=network-online.target discussion-test-gemma.service
Wants=discussion-test-gemma.service
[Service]
User=t3-admin
WorkingDirectory=$D
Environment=SILERO=$D/silero_vad.onnx PYTHONDONTWRITEBYTECODE=1
LoadCredential=gemma-key:/etc/discussion-test/local-key
ExecStart=/usr/bin/bash -c 'exec /srv/hf-speech-to-speech/.venv/bin/python -m uvicorn listen_api:app --host 127.0.0.1 --port 18796 --no-access-log'
Restart=always
RestartSec=2
[Install]
WantedBy=multi-user.target
U
install -d /etc/systemd/system/realtime-voice-cohere-asr.service.d
printf '# Off while Gemma listens. Go back with: sudo listen-use cohere\n[Unit]\nConditionPathExists=/etc/realtime-voice/cohere-on\n' > /etc/systemd/system/realtime-voice-cohere-asr.service.d/90-replaced-by-gemma.conf
# The call engine itself, from this repository. The running one keeps the code it has loaded until it is restarted.
# Existing code and its local config change only with GATEWAY_UPGRADE=1; GATEWAY_ROLLBACK=1 restores .rollback.
H=/home/t3-admin/realtime-hinglish-20261226
GATEWAY_OWNER=t3-admin:t3-admin GATEWAY_UPGRADE="${GATEWAY_UPGRADE:-0}" GATEWAY_ROLLBACK="${GATEWAY_ROLLBACK:-0}" \
  bash "$S/../scripts/upgrade-gateway.sh" "$S/../src/realtime_voice" "$H"
install -m 644 "$S/calls-hinglish.conf" /etc/systemd/system/realtime-voice-gemini.service.d/99-zzzzzz-hinglish.conf
systemctl daemon-reload
systemctl enable realtime-voice-maya realtime-voice-listen
