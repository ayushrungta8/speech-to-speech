"""Call the deployed adapter with paced microphone audio and a sideband connection."""

import asyncio
import io
import json
import os
import subprocess
import sys
import wave
from fractions import Fraction
from pathlib import Path
from time import monotonic
from urllib.request import Request, urlopen

import av
from aiortc import AudioStreamTrack, RTCConfiguration, RTCPeerConnection, RTCSessionDescription
from websockets.asyncio.client import connect


APPROVAL = ("I found two calendar entries with matching names, one shared with the team and one private. "
            "The scheduling change would notify everyone on the shared event. "
            "May I move the shared appointment to Friday at noon?")

class Mic(AudioStreamTrack):
    def __init__(self, text):
        super().__init__()
        self.start = None
        self.set_text(text)

    def set_text(self, text):
        audio_file = os.environ.get("PROBE_WAV")
        wav = Path(audio_file).read_bytes() if audio_file else subprocess.check_output(
            ["espeak-ng", "-s", "145", "--stdout", text]
        )
        with wave.open(io.BytesIO(wav), "rb") as source:
            self.pcm = bytearray(source.readframes(source.getnframes()))
            self.rate = source.getframerate()
        self.sent_at = None

    async def recv(self):
        await super().recv()
        if self.start is None:
            self.start = self._timestamp
        samples = self.rate // 50
        data = bytes(self.pcm[:samples*2]).ljust(samples*2, b"\0") if self._timestamp > 8000 else bytes(samples*2)
        if self._timestamp > 8000:
            del self.pcm[:samples*2]
            if not self.pcm and self.sent_at is None:
                self.sent_at = monotonic()
        frame = av.AudioFrame(format="s16", layout="mono", samples=samples)
        frame.planes[0].update(data)
        frame.sample_rate = self.rate
        frame.pts = round((self._timestamp - self.start) / 8000 * self.rate)
        frame.time_base = Fraction(1, self.rate)
        return frame


def start(base, key, sdp):
    instructions_file = os.environ.get("PROBE_INSTRUCTIONS_FILE")
    instructions = (Path(instructions_file).read_text().rstrip("\n") if instructions_file else
                    "Answer simple questions concisely. Use delegate when asked to do work or use tools.")
    request = Request(base + "/live/sessions", json.dumps({
        "session": {"model": "hf-speech-to-speech", "instructions": instructions},
        "transport": {"type": "webrtc", "sdp": sdp},
    }).encode(), headers={"Content-Type": "application/json", "Authorization": "Bearer " + key})
    with urlopen(request, timeout=20) as response:
        return json.load(response)


async def main():
    base = sys.argv[1]
    test_openers = "--openers" in sys.argv
    test_background = "--background" in sys.argv
    test_ack = "--handoff-ack" in sys.argv
    test_brief = test_background or "--brief" in sys.argv
    delegate = test_openers or test_brief or "--delegate" in sys.argv
    if test_openers and os.environ.get("PROBE_WAV"):
        raise SystemExit("--openers needs espeak-ng to generate two different utterances")
    key = Path(os.environ["PROBE_KEY_FILE"]).read_text().strip()
    if os.environ.get("PROBE_IP"):
        import aioice.ice

        get_host_addresses = aioice.ice.get_host_addresses
        aioice.ice.get_host_addresses = lambda **kwargs: [ip for ip in get_host_addresses(**kwargs) if ip == os.environ["PROBE_IP"]]

    peer = RTCPeerConnection(RTCConfiguration(iceServers=[]))
    task_text = "Are there any important emails I should look at?" if test_brief else (
        "Ask Open Maus Bot to check my calendar." if delegate else "What is two plus two?"
    )
    mic = Mic("Hello there." if test_openers else task_text)
    peer.addTrack(mic)
    channel = peer.createDataChannel("oai-events")
    heard_audio = asyncio.Event()
    heard_both = asyncio.Event()
    sideband_done = asyncio.Event()
    approval_spoken = asyncio.Event()
    greeting_replied = asyncio.Event()
    delegated_inputs = []
    spoken_results = []
    result_held = None
    asked_followup = False
    recap_start = None
    task_started = not test_openers
    checks = set()
    samples = 0
    first_audio_at = None
    tasks = []

    @peer.on("connectionstatechange")
    def state():
        print("media", peer.connectionState, flush=True)

    @channel.on("message")
    def event(raw):
        kind = json.loads(raw)["type"]
        checks.add(kind)
        if {"session.started", "session.input_transcript.delta", "session.output_transcript.delta"} <= checks:
            heard_both.set()

    @peer.on("track")
    def track_received(track):
        async def consume():
            nonlocal samples, first_audio_at
            while True:
                frame = await track.recv()
                pcm = frame.to_ndarray()
                samples += int((abs(pcm.astype("int32")) > 250).sum())
                if samples > 500:
                    if first_audio_at is None:
                        first_audio_at = monotonic()
                    heard_audio.set()
        tasks.append(asyncio.create_task(consume()))

    try:
        await peer.setLocalDescription(await peer.createOffer())
        reply = await asyncio.to_thread(start, base, key, peer.localDescription.sdp)
        print("HTTP created candidate types", [line.split(" typ ")[1].split()[0]
              for line in reply["transport"]["sdp"].splitlines() if line.startswith("a=candidate:")], flush=True)
        session = reply["session"]["id"]
        async with connect(base.replace("http", "ws", 1) + f"/live/sessions/{session}/attach",
                           additional_headers={"Authorization": "Bearer " + key}) as socket:
            assert json.loads(await socket.recv())["type"] == "session.started"
            print("sideband started", flush=True)
            await peer.setRemoteDescription(RTCSessionDescription(sdp=reply["transport"]["sdp"], type="answer"))

            async def monitor():
                nonlocal result_held, asked_followup, recap_start
                ack_result = None
                async for raw in socket:
                    event = json.loads(raw)
                    kind = event["type"]
                    if kind == "session.input_transcript.delta":
                        delegated_inputs.append(event["delta"])
                        print("input", event["delta"], flush=True)
                    if kind == "session.output_transcript.delta":
                        print("output", event["delta"], flush=True)
                        if ack_result is not None:
                            topic = os.environ.get("PROBE_ACK_TOPIC", "calendar").lower()
                            if topic not in event["delta"].lower():
                                raise AssertionError(f"Handoff acknowledgment did not mention {topic!r}")
                            print("Handoff acknowledged before the tool result", flush=True)
                            for command in ack_result:
                                await socket.send(json.dumps(command))
                            ack_result = None
                        if test_openers and not task_started:
                            greeting_replied.set()
                        elif test_brief:
                            spoken_results.append(event["delta"].strip())
                            if recap_start is not None and all(
                                detail in " ".join(spoken_results[recap_start:]).lower()
                                for detail in ("$92", "school", "friday")
                            ):
                                sideband_done.set()
                            if test_background and result_held is not None:
                                if not asked_followup:
                                    asked_followup = True
                                    mic.set_text("Can you repeat what you are checking?")
                                elif mic.sent_at is not None and any(word in spoken_results[-1].lower() for word in ("inbox", "email")):
                                    print("Spoken answer while bot result was still withheld", flush=True)
                                    for command in result_held:
                                        await socket.send(json.dumps(command))
                                    result_held = None
                                    recap_start = len(spoken_results)
                            if spoken_results[-1] == APPROVAL:
                                approval_spoken.set()
                        elif delegate and "appointment" in event["delta"].lower():
                            sideband_done.set()
                    if kind == "session.delegation.created":
                        print("delegation requested", flush=True)
                        answer = "Your appointment is at noon." if delegate else "Two plus two equals four."
                        chunks = [
                            "Yes. Two newsletters can wait. Your bank asks you to verify a suspicious $92 card charge.",
                            "The school needs the permission slip by Friday. "
                            "The rest of the inbox includes routine offers, but none of them require a response.",
                        ] if test_brief else [answer]
                        commands = [{"type": "session.commentary.append",
                                     "delegation_id": event["delegation"]["id"], "content": chunk} for chunk in chunks]
                        if test_ack:
                            ack_result = commands
                        elif test_background:
                            assert result_held is None, "Follow-up was delegated instead of answered"
                            result_held = commands
                            if spoken_results and not asked_followup:
                                asked_followup = True
                                mic.set_text("Can you repeat what you are checking?")
                        else:
                            recap_start = len(spoken_results)
                            for command in commands:
                                await socket.send(json.dumps(command))
                    if kind == "error":
                        print("sideband error", event["error"]["code"], flush=True)
                    if kind == "session.closed":
                        print("sideband closed", event.get("reason"), flush=True)
            task = asyncio.create_task(monitor())
            tasks.append(task)
            async with asyncio.timeout(55 if test_background else 32):
                if test_openers:
                    await greeting_replied.wait()
                    await heard_both.wait()
                    await heard_audio.wait()
                    assert not delegated_inputs, "Opening greeting reached the bot"
                    print("Local greeting time after microphone fixture ended",
                          round((first_audio_at - mic.sent_at) * 1000), "ms", flush=True)
                    mic.set_text(task_text)
                    task_started = True
                    heard_audio.clear()
                    samples = 0
                    first_audio_at = None
                await heard_audio.wait()
                await heard_both.wait()
                if delegate:
                    await sideband_done.wait()
                if test_brief:
                    await socket.send(json.dumps({"type": "session.instructions.append", "content": APPROVAL}))
                    await approval_spoken.wait()
                    assert spoken_results[-1] == APPROVAL
                    recap = " ".join(spoken_results[recap_start:-1]).lower()
                    assert recap.count("$92") == 1 and "in the chat" not in recap
                if test_openers:
                    subject = "email" if test_brief else "calendar"
                    assert len(delegated_inputs) == 1 and subject in delegated_inputs[0].lower()
                print("non-silent samples", samples, flush=True)
            await socket.send('{"type":"session.close"}')
            await asyncio.wait_for(task, 4)
    finally:
        await peer.close()
        for task in tasks:
            task.cancel()
        await asyncio.gather(*tasks, return_exceptions=True)


if __name__ == "__main__":
    asyncio.run(main())
