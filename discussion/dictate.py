"""Dictation comparison: one recording, transcribed by several services. Recordings stay in DATA/dictation."""

import asyncio
import base64
import io
import json
import re
import time
import wave
from secrets import token_hex

import httpx
from fastapi import HTTPException, Request
from fastapi.responses import FileResponse

OPENROUTER = "https://openrouter.ai/api/v1/audio/transcriptions"
LOCAL = "http://127.0.0.1:19803/v1/audio/transcriptions"
MODELS = {
    "dictation-en": "What calls use now (yours, free)", "hinglish-apex": "Apex (yours, free)",
    "x-ai/grok-stt-2.0": "Grok STT 2.0", "openai/whisper-large-v3": "Whisper large-v3",
    "elevenlabs/scribe-v3": "ElevenLabs Scribe v3", "google/gemini-3.5-transcribe": "Gemini 3.5 Transcribe",
    "openai/gpt-transcribe": "GPT Transcribe", "microsoft/mai-transcribe-2.5": "Microsoft MAI 2.5",
    "deepgram/nova-3": "Deepgram Nova-3", "qwen/qwen-audio-3.1-asr-flash": "Qwen ASR Flash",
    "meta/muse-voice-transcribe-1.0": "Meta Muse", "assemblyai/universal-3-6-pro": "AssemblyAI 3.6 Pro",
}
TEXT = ("Yaar, kal maine apne home server pe ek Docker container deploy kiya, lekin Nginx reverse proxy baar baar 502 error "
        "de raha tha. Pehle mujhe laga DNS ka issue hai, phir logs check kiye toh pata chala ki Postgres ka port hi galat tha. "
        "Ab sochta hoon ki Tailscale use karun ya Cloudflare tunnel, kyunki mera ISP mujhe CGNAT ke peeche rakhta hai. "
        "Waise ek baat batao, agar WebSocket connection beech mein drop ho jaye, toh client ko kaise pata chalta hai ki "
        "reconnect karna hai? Aur latency kam karne ke liye Redis cache lagana sahi rahega, ya pehle database queries "
        "optimize karni chahiye?")
# The word, and the spellings in either script that still say it.
TERMS = {
    "home server": "home ?server|होम ?सर्वर", "Docker": "docker|डॉकर|डाकर", "container": "container|कंटेनर|कन्टेनर",
    "deploy": "deploy|डि?प्लॉ?य|डिप्लॉय|डेप्लॉय", "Nginx": "nginx|engine ?x|एनजिनएक्स|एनजिनेक्स|इंजिन ?एक्स|इंजन ?एक्स",
    "reverse proxy": "reverse proxy|रिवर्स प्रॉ?क्सी", "502": "502|५०२|five hundred (and )?two", "DNS": r"\bdns\b|डीएनएस", "logs": r"\blogs?\b|लॉग्स|लॉग",
    "Postgres": "postgres|पोस्ट ?ग्रे", "port": r"\bport\b|पोर्ट", "Tailscale": "tail ?scale|टेल ?स्केल",
    "Cloudflare tunnel": "(cloud ?flare|क्लाउड ?फ्?लेयर) (tunnel|टनल)", "ISP": r"\bisp\b|आईएसपी", "CGNAT": r"\bcg ?nat\b|सीजी ?न[ैे]?ट",
    "WebSocket": "web ?socket|वेब ?सॉकेट", "connection": "connection|कनेक्शन", "client": "client|क्लाइंट",
    "reconnect": "re ?connect|री ?कनेक्ट|रिकनेक्ट", "latency": "latency|लेटे(ं|न्)सी", "Redis": r"\bredis\b|रे?डिस",
    "cache": r"\bcache\b|कैश", "database queries": "(database|ड[ेा]टाबेस) (quer|क्व)", "optimize": "optimi[sz]e|ऑप्टिमाइ[जज़]",
}


def missed(text):
    text = re.sub(r"\s+", " ", re.sub(r"[-.,]", " ", text.lower().replace("़", "")))
    return [name for name, pattern in TERMS.items() if not re.search(pattern.replace("़", ""), text)]


def setup(app, check, data, openrouter_key, dictation_key):
    folder = data / "dictation"
    folder.mkdir(exist_ok=True)
    one_local = asyncio.Lock()  # the two local models share one graphics card

    def wav_of(name):
        file = folder / f"{name}.wav"
        if not re.fullmatch(r"[0-9a-f]{12}", name) or not file.exists():
            raise HTTPException(404)
        return file

    async def transcribe(model, sound):
        async with httpx.AsyncClient(timeout=60) as http:
            if "/" not in model:
                async with one_local:
                    start = time.monotonic()
                    r = await http.post(LOCAL, headers={"Authorization": "Bearer " + dictation_key},
                                        data={"model": model, "style": "raw"}, files={"file": ("a.wav", sound, "audio/wav")})
            else:
                body = {"model": model, "input_audio": {"data": base64.b64encode(sound).decode(), "format": "wav"}}
                for attempt in range(3):
                    start = time.monotonic()
                    r = await http.post(OPENROUTER, headers={"Authorization": "Bearer " + openrouter_key}, json=body)
                    if r.status_code not in (402, 429, 500, 502, 503):
                        break
                    await asyncio.sleep(2)
            seconds = time.monotonic() - start
        if r.status_code != 200:
            raise RuntimeError(f"Error {r.status_code}: {r.text[:160]}")
        out = r.json()
        return out.get("text", "").strip(), seconds, (out.get("usage") or {}).get("cost") or 0

    @app.get("/dictate")
    async def dictate_page(request: Request):
        check(request)
        return FileResponse(data.parent / "dictate.html", headers={"Cache-Control": "no-store"})

    @app.get("/api/dictate")
    async def dictate_setup(request: Request):
        check(request)
        return {"text": TEXT, "models": MODELS, "terms": len(TERMS)}

    @app.post("/api/dictate")
    async def dictate_upload(request: Request):
        """16 kHz mono PCM16, at most two minutes."""
        check(request)
        pcm = bytearray()
        async for part in request.stream():
            pcm += part
            if len(pcm) > 32000 * 121:
                raise HTTPException(413)
        if len(pcm) < 32000 or len(pcm) % 2:
            raise HTTPException(400, "Too short")
        sound = io.BytesIO()
        with wave.open(sound, "wb") as w:
            w.setnchannels(1), w.setsampwidth(2), w.setframerate(16000), w.writeframes(pcm)
        name = token_hex(6)
        (folder / f"{name}.wav").write_bytes(sound.getvalue())
        return {"id": name, "seconds": len(pcm) / 32000}

    @app.get("/api/dictate/{name}/sound")
    async def dictate_sound(name: str, request: Request):
        check(request)
        return FileResponse(wav_of(name))

    @app.post("/api/dictate/{name}")
    async def dictate_run(name: str, request: Request, model: str):
        check(request)
        file = wav_of(name)
        if model not in MODELS:
            raise HTTPException(404)
        try:
            text, seconds, cost = await transcribe(model, file.read_bytes())
            result = {"model": model, "text": text, "seconds": round(seconds, 2), "cost": cost, "missed": missed(text)}
        except (httpx.HTTPError, RuntimeError, ValueError) as error:
            result = {"model": model, "error": str(error) or "No answer within a minute"}
        with (folder / f"{name}.jsonl").open("a") as f:
            f.write(json.dumps(result, ensure_ascii=False) + "\n")
        return result
