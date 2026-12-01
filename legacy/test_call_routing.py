"""Regression tests for keeping call actions on the bot's sideband."""

import asyncio
import json
import unittest
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock, patch

from aiortc import RTCConfiguration

from gateway import LiveCall
from luna import LunaSession
from luna_subscription import Subscription, first_sentence


class RoutingPolicyTests(unittest.TestCase):
    def test_sentence_streaming_waits_past_an_abbreviation(self):
        self.assertEqual(first_sentence("I called Dr. Lee today. The"), "I called Dr. Lee today.")
        self.assertEqual(first_sentence("I found the first"), "")


class LiveRoutingTests(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self):
        upstream = SimpleNamespace(close=AsyncMock())
        with patch("gateway.media_config", return_value=RTCConfiguration(iceServers=[])):
            self.call = LiveCall(upstream, "fixture")
        self.captions = []
        self.call.channel = SimpleNamespace(readyState="open", send=lambda text: self.captions.append(json.loads(text)))
        self.addAsyncCleanup(self.call.close)

    def sideband_types(self):
        types = []
        while not self.call.pending_events.empty():
            types.append(self.call.pending_events.get_nowait()["type"])
        return types

    async def test_model_controls_local_and_bot_turns(self):
        self.call.model_reply = AsyncMock(side_effect=[
            ("Hey, what’s up?", False),
            ("Let me check your calendar.", True),
            ("You’re welcome.", False),
        ])
        await self.call.route_transcript("Hey!", 0, 0, 1)
        self.assertEqual(self.sideband_types(), [])
        self.assertEqual(self.captions[0]["delta"], "Hey! ")
        self.assertEqual(self.call.announcements.get_nowait(), ("Hey, what’s up?", 0, None))

        await self.call.route_transcript("Can you check my calendar?", 0, 1, 2)
        self.assertEqual(self.sideband_types(), ["session.input_transcript.delta", "session.delegation.created"])
        self.assertEqual(len(self.call.pending_delegations), 1)
        self.assertEqual(self.call.announcements.get_nowait(), ("Let me check your calendar.", 0, None))

        await self.call.route_transcript("Thanks!", 0, 2, 3)
        self.assertEqual(self.sideband_types(), [])
        self.assertEqual(self.call.announcements.get_nowait(), ("You’re welcome.", 0, None))

    async def test_result_waits_until_caller_turn_finishes(self):
        self.call.caller_turn_pending = 1
        self.call.caller_turn_ready.clear()
        self.call.model_reply = AsyncMock(return_value=("Here is the update.", False))
        with patch("gateway.RESULT_TURN_GRACE_SECONDS", 0):
            result = asyncio.create_task(self.call.announce_result("Done.", "turn_fixture"))
            await asyncio.sleep(0)
            self.call.model_reply.assert_not_awaited()
            await self.call.handle_caller_turn("Thanks", 0, 0, 1)
            await asyncio.wait_for(result, 1)
        self.assertEqual([call.args[0] for call in self.call.model_reply.await_args_list], ["turn", "result"])

    async def test_caller_interrupts_inflight_recap_and_gets_answer_before_retry(self):
        from openrouter_voice import OpenRouterSession

        self.call.model = OpenRouterSession("", Mock())
        started = asyncio.Event()
        order = []

        async def reply(action, *args, **kwargs):
            order.append(action)
            if order == ["result"]:
                started.set()
                await asyncio.Future()
            return "Spoken answer.", False

        self.call.model_reply = reply
        with patch("gateway.RESULT_TURN_GRACE_SECONDS", 0):
            result = asyncio.create_task(self.call.announce_result("Done.", "turn_fixture"))
            await asyncio.wait_for(started.wait(), 1)
            self.call.caller_quiet.clear()
            self.call.interrupt_result()
            self.call.caller_turn_pending = 1
            self.call.caller_turn_ready.clear()
            self.call.caller_quiet.set()
            await self.call.handle_caller_turn("Wait, what?", 0, 0, 1)
            await asyncio.wait_for(result, 1)
        self.assertEqual(order, ["result", "turn", "result"])

    async def test_only_recognizable_speech_cancels_playback(self):
        self.call.audio.pcm.extend(b"playing")
        self.call.active_input = "input_fixture"
        for marker in ("[noise]", "(silence)", "...", "[music] [noise]"):
            self.call.confirm_speech("input_fixture", marker, partial=True)
        self.assertEqual(self.call.audio.pcm, b"playing")
        self.assertEqual(self.call.speech_generation, 0)
        self.call.confirm_speech("input_fixture", "Stop", partial=True)
        self.assertEqual(self.call.audio.pcm, b"")
        self.assertEqual(self.call.speech_generation, 1)
        self.call.confirm_speech("input_fixture", "Stop for a second", partial=False)
        self.assertEqual(self.call.speech_generation, 1)

    async def test_mixed_script_never_switches_to_another_voice(self):
        import httpx

        synth = Mock(return_value=b"audio")
        self.call.isla_voice = SimpleNamespace(pcm=synth)
        gpu = Mock()
        text = "It will rain this evening in กรุงเทพ."
        self.assertEqual([chunk async for chunk in self.call.speech_chunks(gpu, text)], [(b"audio", 24000)])
        synth.assert_called_once_with(text)
        synth.side_effect = ValueError("unsupported text")
        with self.assertRaises(httpx.DecodingError):
            async for _ in self.call.speech_chunks(gpu, text):
                pass
        gpu.stream.assert_not_called()

    async def test_tool_returns_a_receipt_before_any_bot_result(self):
        subscription = Subscription()
        subscription.job_id = "turn_fixture"
        subscription.speech.append("I’ll check your inbox.")
        reader = asyncio.StreamReader()
        reader.feed_data(b"{}\n")
        writer = Mock(drain=AsyncMock(), wait_closed=AsyncMock())
        await asyncio.wait_for(subscription.delegate(reader, writer), 0.5)
        self.assertEqual(subscription.events.get_nowait(), {"event": "delegation"})
        receipt = json.loads(writer.write.call_args.args[0])["text"]
        self.assertIn("turn_fixture", receipt)
        self.assertIn("result will arrive separately", receipt)
        self.assertEqual(subscription.handoff_speech, "I’ll check your inbox.")
        self.assertEqual(subscription.speech, [])

    async def test_streamed_handoff_suppresses_a_reworded_acknowledgment(self):
        model = LunaSession("")
        model.reader = asyncio.StreamReader()
        model.writer = Mock(drain=AsyncMock(), wait_closed=AsyncMock())
        for event in (
            {"event": "speech", "speech": "I’ll check that for you."},
            {"event": "delegation"},
            {"speech": "I’ll check that for you. I’m starting the lookup now."},
        ):
            model.reader.feed_data((json.dumps(event) + "\n").encode())
        spoken = Mock(return_value=True)
        reply = await model.request("turn", "What's the weather?", "turn_1", on_speech=spoken)
        self.assertEqual(reply, ("", True))
        spoken.assert_called_once_with("I’ll check that for you.")

    async def test_local_turn_speaks_answer_without_commentary(self):
        subscription = Subscription()
        subscription.thread = "thread_fixture"
        subscription.rpc = AsyncMock()
        stdout = asyncio.StreamReader()
        subscription.proc = SimpleNamespace(stdout=stdout)
        commentary = {"type": "agentMessage", "id": "progress", "phase": "commentary"}
        answer = {"type": "agentMessage", "id": "answer", "phase": "final_answer"}
        for method, params in (
            ("item/started", {"item": commentary}),
            ("item/agentMessage/delta", {"itemId": "progress", "delta": "Hello, good to see you. "}),
            ("item/completed", {"item": {**commentary, "text": "Hello, good to see you."}}),
            ("item/completed", {"item": {**answer, "text": "Hi! How can I help?"}}),
            ("turn/completed", {"turn": {"status": "completed"}}),
        ):
            stdout.feed_data((json.dumps({"method": method, "params": params}) + "\n").encode())
        await subscription.listen("Hello", "turn_fixture")
        events = [subscription.events.get_nowait() for _ in range(subscription.events.qsize())]
        self.assertEqual([e["speech"] for e in events if e.get("event") == "speech"], ["Hi! How can I help?"])


class OpenRouterRoutingTests(unittest.IsolatedAsyncioTestCase):
    async def test_background_delegation_and_followup_share_history(self):
        import httpx
        from openrouter_voice import OpenRouterSession

        requests = []
        delegated = Mock()
        responses = iter([
            [
                {"content": "The weather is sunny.",
                 "tool_calls": [{"index": 0, "id": "weather", "function": {"name": "delegate", "arguments": "{"}}]},
                {"tool_calls": [{"index": 0, "function": {"arguments": '"acknowledgment":"I’ll check your forecast."}'}}]},
            ],
            [{"reasoning": "private reasoning"}, {"content": "I’m checking your weather forecast."}],
            [{"content": "Rain is expected in Porto. Bring an umbrella."}],
        ])

        def request_handler(request):
            data = json.loads(request.content)
            requests.append(data)
            parts = next(responses)
            finished = "tool_calls" if "tool_calls" in parts[0] else "stop"
            events = [{"choices": [{"delta": part}]} for part in parts]
            events.append({"choices": [{"delta": {}, "finish_reason": finished}]})
            body = "".join("data: " + json.dumps(event) + "\n\n" for event in events) + "data: [DONE]\n\n"
            return httpx.Response(200, text=body)

        async with httpx.AsyncClient(transport=httpx.MockTransport(request_handler)) as client:
            session = OpenRouterSession("Voice instructions.", client)
            self.assertEqual(await session.request("turn", "What's the weather?", "turn_fixture", delegated),
                             ("I’ll check your forecast.", True))
            delegated.assert_called_once()
            self.assertEqual(await session.request("turn", "What are you checking?", "turn_followup"),
                             ("I’m checking your weather forecast.", False))
            speak = Mock(return_value=True)
            self.assertEqual(await session.request("result", "Porto expects rain.", "turn_fixture", on_speech=speak),
                             ("Bring an umbrella.", False))
            speak.assert_called_once_with("Rain is expected in Porto.")
        self.assertEqual(requests[0]["provider"]["only"], ["google-ai-studio"])
        self.assertEqual(requests[1]["messages"][-2]["role"], "tool")
        self.assertIsNone(requests[1]["messages"][-3]["content"])
        self.assertEqual(requests[-1]["tool_choice"], "none")
        self.assertEqual(json.loads(requests[-1]["messages"][-1]["content"])["job_id"], "turn_fixture")
