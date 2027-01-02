#!/usr/bin/env python3
"""Render a multi-speaker story with Maya and write one 24 kHz mono WAV.

Story JSON: {"voices": {"narrator": "anirban", ...},
             "lines": [{"speaker": "narrator", "text": "..."}, ...]}
Each line may set "pause_after_ms" (default 250).
Maya's own leading/trailing silence is trimmed, and overly long internal
silences are shortened to --max-gap-ms so pauses sound natural.
"""

import argparse
import array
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
    if len(data) % 2:
        data = data[:-1]
    a = array.array("h")
    a.frombytes(data)
    return a


def silent_runs(a, threshold, min_len):
    runs = []
    start = None
    for i, s in enumerate(a):
        if abs(s) < threshold:
            if start is None:
                start = i
        elif start is not None:
            if i - start >= min_len:
                runs.append((start, i))
            start = None
    if start is not None and len(a) - start >= min_len:
        runs.append((start, len(a)))
    return runs


def trim(a, threshold, pad_ms=20):
    runs = silent_runs(a, threshold, 1)
    if not runs:
        return a
    start, end = 0, len(a)
    if runs[0][0] == 0:
        start = max(0, runs[0][1] - int(RATE * pad_ms / 1000))
    if runs[-1][1] == len(a):
        end = min(len(a), runs[-1][0] + int(RATE * pad_ms / 1000))
    return a[start:end]


def shorten_gaps(a, threshold, max_ms):
    """Shrink silent runs longer than max_ms to max_ms, keeping the ends."""
    if max_ms <= 0:
        return a
    max_len = int(RATE * max_ms / 1000)
    out = array.array("h")
    pos = 0
    for start, end in silent_runs(a, threshold, max_len + 1):
        out.extend(a[pos:start])
        half = max_len // 2
        out.extend(a[start:start + half])
        out.extend(a[end - (max_len - half):end])
        pos = end
    out.extend(a[pos:])
    return out


def pause(ms):
    return array.array("h", [0]) * int(RATE * ms / 1000)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("story")
    p.add_argument("out")
    p.add_argument("--url", default="http://127.0.0.1:18795")
    p.add_argument("--key-file", default="/etc/discussion-test/local-key")
    p.add_argument("--threshold", type=int, default=250, help="silence threshold in PCM16 units")
    p.add_argument("--max-gap-ms", type=int, default=450, help="cap on pauses inside a clip; 0 disables")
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
        pcm = trim(pcm, a.threshold)
        pcm = shorten_gaps(pcm, a.threshold, a.max_gap_ms)
        chunks.append(pcm)
        pause_ms = line.get("pause_after_ms", 250)
        if i == len(story["lines"]) - 1:
            pause_ms = 0
        if pause_ms:
            chunks.append(pause(pause_ms))
        print(f"{i + 1}/{len(story['lines'])} {line['speaker']}({voice}): {len(pcm) / RATE:.2f}s", flush=True)
    with wave.open(a.out, "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(RATE)
        w.writeframes(b"".join(c.tobytes() for c in chunks))
    print(f"Wrote {a.out}")


if __name__ == "__main__":
    main()
