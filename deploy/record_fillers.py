"""Record the short fillers of normal calls in Hinglish, in Maya's voice. Run as root."""
import io
import sys
import wave
from pathlib import Path

import httpx
import numpy as np

# The file is named after the English filler that the call service picks. What is said is its Hinglish match.
SAY = {"yeah": "हाँ.", "oh": "अच्छा?", "really": "सच में?", "wow": "वाह.", "ohnice": "अरे वाह!", "ohgreat": "अरे, बढ़िया!",
       "haha": "Haha.", "ohno": "अरे, ओह.", "ahsorry": "अरे, sorry यार.", "ohthatstough": "हाँ, मुश्किल है ये.",
       "ihearyou": "हाँ, समझ आ रहा है.", "so": "तो,", "okay": "ठीक है."}
KEY = Path("/etc/openmaus-realtime/speech-api-key").read_text().strip()
VOICE = (sys.argv[1] if len(sys.argv) > 1 else "tanushree").strip().lower()
OUT = Path("/home/t3-admin/voice/fillers-hinglish") / VOICE


def heard(pcm):
    file = io.BytesIO()
    with wave.open(file, "wb") as w:
        w.setparams((1, 2, 24000, 0, "NONE", ""))
        w.writeframes(pcm)
    return httpx.post("http://127.0.0.1:18796/v1/audio/transcriptions", files={"file": ("a.wav", file.getvalue())}, timeout=60).json()["text"]


def trim(pcm):
    a = np.frombuffer(pcm, np.int16)
    loud = np.flatnonzero(np.abs(a.astype(np.int32)) > 400)
    return a[loud[0]:loud[-1] + 1].tobytes() if loud.size else b""


OUT.mkdir(parents=True, exist_ok=True)
for name, words in SAY.items():
    takes = []
    for _ in range(5):
        reply = httpx.post("http://127.0.0.1:18795/v1/audio/speech", headers={"Authorization": f"Bearer {KEY}"},
                           json={"voice": VOICE, "input": words}, timeout=30)
        reply.raise_for_status()
        takes.append(trim(reply.content))
    # A take of middling length is the safest: a long one rambles, and a very short one is cut off.
    clip = sorted(takes, key=len)[2]
    if 4800 < len(clip) <= 48000 * 1.5:
        (OUT / f"{name}.pcm").write_bytes(clip)
        print(f"{name}: {len(clip) / 48000:.2f}s, heard as {heard(clip)!r}")
    else:
        (OUT / f"{name}.pcm").unlink(missing_ok=True)
        print(f"{name}: left silent, {len(clip) / 48000:.2f}s")
