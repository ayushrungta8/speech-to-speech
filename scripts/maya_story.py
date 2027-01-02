#!/usr/bin/env python3
"""Render a multi-speaker story with Maya and write one 24 kHz mono WAV.

Story JSON: {"voices": {"narrator": "anirban", ...},
             "lines": [{"speaker": "narrator", "text": "..."}, ...]}
Each line may set "pause_after_ms" (default 450).
"""

import argparse
import json
import sys
import urllib.request
import wave

RATE = 24000


def speak(url, key, voice, text):
    body = json.dumps({"voice": voice, "input": text}, ensure_ascii=False).encode()
    req = urllib.request.Request(
        url.rstrip("/") + "/v1/audio/speech", data=body,
        headers={"Authorization": "Bearer " + key, "Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=180) as r:
        data = r.read()
    return data if len(data) % 2 == 0 else data[:-1]


def main():
    p = argparse.ArgumentParser()
    p.add_argument("story")
    p.add_argument("out")
    p.add_argument("--url", default="http://127.0.0.1:18795")
    p.add_argument("--key-file", default="/etc/discussion-test/local-key")
    a = p.parse_args()
    key = open(a.key_file).read().strip()
    story = json.load(open(a.story, encoding="utf-8"))
    voices = story["voices"]
    chunks = []
    for i, line in enumerate(story["lines"]):
        voice = voices[line["speaker"]]
        pcm = speak(a.url, key, voice, line["text"])
        if not pcm:
            sys.exit(f"Empty audio for line {i}: {line['text'][:40]}")
        chunks.append(pcm)
        pause = line.get("pause_after_ms", 450)
        if pause:
            chunks.append(b"\x00\x00" * int(RATE * pause / 1000))
        print(f"{i + 1}/{len(story['lines'])} {line['speaker']}({voice}): {len(pcm) / 2 / RATE:.2f}s", flush=True)
    with wave.open(a.out, "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(RATE)
        w.writeframes(b"".join(chunks))
    print(f"Wrote {a.out}")


if __name__ == "__main__":
    main()
