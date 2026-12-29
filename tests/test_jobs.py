"""Stable background jobs, revisions and truthful delayed results."""

import asyncio
import json

import pytest

from realtime_voice import bot_results, jobs
from realtime_voice.gemini_live import GeminiSession


def update(job_id, revision, status, result="", progress=""):
    payload = {"job_id": job_id, "revision": revision, "status": status}
    if result:
        payload["result"] = result
    if progress:
        payload["progress"] = progress
    return "[Mochi update] " + json.dumps(payload)


def queued(tracker, call_id, request, job_id=None):
    dispatched = tracker.dispatch(call_id, request, job_id)
    tracker.record_receipt(call_id, {"status": "queued", "result": "Queued."})
    return dispatched


def test_tool_schema_and_reference_are_narrow():
    weather = {"name": "weather", "parameters": {"type": "object", "properties": {"city": {"type": "string"}}}}
    delegate = {"name": "delegate", "parameters": {"type": "object", "properties": {"request": {"type": "string"}}}}
    decorated = jobs.decorate_tools([weather, delegate])
    assert decorated[0] is weather
    assert set(decorated[1]["parameters"]["properties"]) == {"request", "job_id"}
    cleaned, reference = jobs.take_job_reference({"request": "Check Friday.", "job_id": "job_1"})
    assert cleaned == {"request": "Check Friday."} and reference == "job_1"


def test_followup_while_queued_keeps_both_jobs_independent():
    tracker = jobs.JobTracker()
    first = queued(tracker, "c1", "Check tomorrow's flight.")
    second = queued(tracker, "c2", "Tell me a joke.")
    assert first.job_id != second.job_id
    assert tracker.version(first.job_id).status == "queued"
    assert tracker.version(second.job_id).status == "queued"
    delivered = tracker.update(update(second.job_id, 1, "done", "Two ducks walk into a bar."))
    assert "Two ducks" in delivered
    assert tracker.version(first.job_id).status == "queued"
    assert tracker.active_requests() == ["Check tomorrow's flight."]


def test_revised_lookup_supersedes_only_the_old_lookup():
    tracker = jobs.JobTracker()
    first = queued(tracker, "c1", "Check tomorrow's flight.")
    revised = tracker.dispatch("c2", "Check Friday's flight.", first.job_id)
    assert revised.job_id == first.job_id and revised.revision == 2
    assert tracker.version(first.job_id, 1).status == "superseded"
    assert tracker.update(update(first.job_id, 1, "done", "Tomorrow at six.")) is None
    tracker.record_receipt("c2", {"status": "working", "result": "Started."})
    assert tracker.update(update(first.job_id, 1, "done", "Tomorrow at six.")) is None
    shown = tracker.update(update(first.job_id, 2, "done", "Friday at six."))
    assert "Friday at six." in shown and "revision 2" in shown
    assert tracker.update(update(first.job_id, 2, "done", "Friday at six.")) is None


def test_out_of_order_and_duplicate_completions_are_suppressed():
    tracker = jobs.JobTracker()
    first = queued(tracker, "c1", "Check tomorrow's flight.")
    tracker.dispatch("c2", "Check Friday's flight.", first.job_id)
    tracker.record_receipt("c2", {"status": "working", "result": "Started."})
    shown = tracker.update(update(first.job_id, 2, "done", "Friday at six."))
    assert "Friday at six." in shown
    assert tracker.update(update(first.job_id, 1, "done", "Tomorrow at six.")) is None
    assert tracker.update(update(first.job_id, 2, "done", "Friday at six.")) is None
    assert tracker.update(update(first.job_id, 2, "done", "Friday, slightly reworded.")) is None
    assert tracker.update(update(first.job_id, 2, "working", progress="Still going")) is None
    assert not tracker.has_active()


def test_duplicate_active_call_is_rejected_without_a_second_dispatch():
    tracker = jobs.JobTracker()
    first = queued(tracker, "c1", "Pay Rahul 15000.")
    duplicate = tracker.dispatch("c2", "Pay Rahul 15000.", first.job_id)
    assert duplicate.duplicate and duplicate.job_id == first.job_id
    assert duplicate.payload["status"] == "queued"
    assert list(tracker.job(first.job_id).versions) == [1]


def test_action_revisions_are_never_silently_superseded():
    tracker = jobs.JobTracker()
    first = queued(tracker, "c1", "Book a flight on Friday.")
    second = tracker.dispatch("c2", "Book a flight on Saturday.", first.job_id)
    assert second.job_id == first.job_id and second.revision == 2
    assert tracker.version(first.job_id, 1).status == "queued"
    assert tracker.version(first.job_id, 2).status == "dispatched"
    assert tracker.update(update(first.job_id, 1, "done", "Friday booked.")) is not None
    assert "Friday booked." in tracker.version(first.job_id, 1).result


def test_unclear_request_is_not_treated_as_a_supersedable_lookup():
    tracker = jobs.JobTracker()
    first = queued(tracker, "c1", "Rahul fifteen thousand.")
    tracker.dispatch("c2", "Rahul fifteen thousand on Friday.", first.job_id)
    assert tracker.version(first.job_id, 1).status == "queued"


@pytest.mark.parametrize("status, wording", [
    ("unknown", "unknown"),
    ("not_sent", "not sent"),
    ("failed", "failed"),
    ("cancelled", "cancelled by the worker"),
])
def test_unknown_and_worker_reported_statuses_stay_truthful(status, wording):
    tracker = jobs.JobTracker()
    first = queued(tracker, "c1", "Send the email.")
    shown = tracker.update(update(first.job_id, 1, status, "The worker said so."))
    assert wording in shown and "The worker said so." in shown
    assert tracker.update(update(first.job_id, 1, status, "The worker said so.")) is None
    assert not tracker.has_active()


def test_unknown_outcome_can_later_resolve_once():
    tracker = jobs.JobTracker()
    first = queued(tracker, "c1", "Delete the draft.")
    assert "unknown outcome" in tracker.update(update(first.job_id, 1, "unknown", "No reply."))
    resolved = tracker.update(update(first.job_id, 1, "done", "The worker confirmed it was deleted."))
    assert resolved and "deleted" in resolved
    assert tracker.update(update(first.job_id, 1, "done", "The worker confirmed it was deleted.")) is None


def test_progress_is_delivered_and_identical_progress_is_deduplicated():
    tracker = jobs.JobTracker()
    first = queued(tracker, "c1", "Search the archive.")
    assert "3 of 10" in tracker.update(update(first.job_id, 1, "working", progress="3 of 10 files."))
    assert tracker.update(update(first.job_id, 1, "working", progress="3 of 10 files.")) is None
    assert "6 of 10" in tracker.update(update(first.job_id, 1, "working", progress="6 of 10 files."))


def test_legacy_updates_settle_by_title_or_single_open_job_and_suppress_duplicates():
    tracker = jobs.JobTracker()
    first = queued(tracker, "c1", "Check the weather.")
    second = queued(tracker, "c2", "Count the boxes.")
    unmatched = "[Mochi update] Ryan finished: something else. Result: x"
    assert tracker.update(unmatched) == unmatched
    assert tracker.has_active()
    matched = "[Mochi update] Ryan finished: Count the boxes. Result: 11"
    assert tracker.update(matched) == matched
    assert tracker.version(second.job_id).status == "reported"
    assert tracker.active_requests() == ["Check the weather."]
    reworded = "[Mochi update] Ryan finished: reworded. Result: Sunny"
    assert tracker.update(reworded) == reworded
    assert not tracker.has_active()
    assert tracker.update(reworded) is None


def test_legacy_stale_revision_is_not_mistaken_for_the_only_open_job():
    tracker = jobs.JobTracker()
    first = queued(tracker, "c1", "Check tomorrow's flight.")
    tracker.dispatch("c2", "Check Friday's flight.", first.job_id)
    tracker.record_receipt("c2", {"status": "working", "result": "Started."})
    stale = "[Mochi update] Ryan finished: Check tomorrow's flight. Result: Tomorrow."
    assert tracker.update(stale) is None
    assert tracker.version(first.job_id, 2).status == "working"
    fresh = "[Mochi update] Ryan finished: Check Friday's flight. Result: Friday."
    assert tracker.update(fresh) == fresh
    assert not tracker.has_active()


def test_unmatched_legacy_update_with_no_jobs_is_still_sent_to_the_model():
    tracker = jobs.JobTracker()
    text = "[Mochi update] Ryan finished: job 1. Result: 1."
    assert tracker.update(text) == text


def test_structured_update_for_unknown_job_recovers_after_hard_reconnect():
    tracker = jobs.JobTracker()
    delivered = tracker.update(update("job_old", 2, "done", "Friday at six."))
    assert "Friday at six." in delivered
    assert tracker.update(update("job_old", 2, "done", "Friday at six.")) is None
    assert tracker.version("job_old", 2).status == "done"


def test_malformed_structured_update_is_dropped():
    tracker = jobs.JobTracker()
    assert tracker.update('[Mochi update] {"job_id": "job_bad", "status": "maybe"}') is None
    assert tracker.update('[Mochi update] {"job_id": "job_bad", "status": "done"') is None


class Gateway:
    """Run a real GeminiSession with a scripted engine and client socket."""

    def __init__(self):
        self.events = asyncio.Queue()
        self.responses, self.results, self.texts, self.sent = [], [], [], []
        gateway = self

        class Engine:
            async def events(self):
                while True:
                    event = await gateway.events.get()
                    if event is None:
                        return
                    yield event

            async def respond(self, ask, texts, tools=True):
                gateway.responses.append((ask, list(texts), tools))
                gateway.events.put_nowait(
                    {"type": "response_started", "response": {"metadata": {"ask": ask}}})
                gateway.events.put_nowait({"type": "response_finished"})

            async def add_text(self, role, text):
                gateway.texts.append((role, text))

            async def submit_tool_result(self, call_id, output):
                gateway.results.append((call_id, json.loads(output)))

            async def cancel_response(self):
                pass

        class Socket:
            async def send_json(self, message):
                gateway.sent.append(message)

        self.bridge = GeminiSession(Engine(), {"inputAudioTranscription": {}, "outputAudioTranscription": {}})
        self.socket = Socket()

    async def start(self):
        self.worker = asyncio.create_task(self.bridge.send_events(self.socket))
        self.turns = asyncio.create_task(self.bridge.send_client_turns())

    async def stop(self):
        for task in (self.worker, self.turns):
            task.cancel()
        await asyncio.gather(self.worker, self.turns, return_exceptions=True)

    def push(self, *events):
        for event in events:
            self.events.put_nowait(event)

    async def idle(self, predicate=lambda: True):
        async def ready():
            await asyncio.sleep(0)
            return (
                predicate() and not self.bridge.active_response and self.bridge.asking is None
                and not self.bridge.client_turns and not self.bridge.updates
            )
        async with asyncio.timeout(1):
            while not await ready():
                await asyncio.sleep(0.005)

    async def text(self, text):
        await self.bridge.receive({"clientContent": {
            "turns": [{"role": "user", "parts": [{"text": text}]}], "turnComplete": True,
        }}, self.socket)
        await self.idle()

    async def tool_call(self, call_id, arguments, expect=True):
        before_tools = len([m for m in self.sent if "toolCall" in m])
        before_results = len(self.results)
        self.push(
            {"type": "response_started"},
            {"type": "tool_call", "call_id": call_id, "name": "delegate", "arguments": json.dumps(arguments)},
            {"type": "response_finished"},
        )
        async with asyncio.timeout(1):
            while len([m for m in self.sent if "toolCall" in m]) == before_tools:
                if expect or len(self.results) > before_results:
                    if not expect:
                        break
                    await asyncio.sleep(0.005)
                else:
                    await asyncio.sleep(0.005)
        await self.idle()

    async def tool_result(self, call_id, response):
        self.bridge.pending_tools.add(call_id)
        await self.bridge.receive({"toolResponse": {"functionResponses": [
            {"id": call_id, "name": "delegate", "response": response},
        ]}}, self.socket)
        await self.idle()

    def last_call(self):
        return next(m["toolCall"]["functionCalls"][0] for m in reversed(self.sent) if "toolCall" in m)


def test_gateway_followup_revision_and_stale_duplicate_updates():
    async def scenario():
        gateway = Gateway()
        await gateway.start()
        try:
            await gateway.tool_call("c1", {"request": "Check tomorrow's flight."})
            first = gateway.last_call()
            assert set(first["args"]) == {"request"} and first["revision"] == 1
            job_id = first["job_id"]
            await gateway.tool_result("c1", {"status": "queued", "result": "Queued."})
            assert gateway.results[-1][1]["job_id"] == job_id
            assert gateway.bridge.tracker.version(job_id).status == "queued"

            before = len(gateway.responses)
            await gateway.text("While that runs, tell me a joke.")
            assert len(gateway.responses) == before + 1
            assert gateway.bridge.tracker.version(job_id).status == "queued"
            assert "While that runs" in gateway.responses[-1][1][0][1]

            await gateway.tool_call("c2", {"request": "Check Friday's flight.", "job_id": job_id})
            revised = gateway.last_call()
            assert revised["job_id"] == job_id and revised["revision"] == 2
            assert revised["args"] == {"request": "Check Friday's flight."}
            await gateway.tool_result("c2", {"status": "working", "result": "Started."})

            before = len(gateway.responses)
            await gateway.text(update(job_id, 1, "done", "Tomorrow at six."))
            assert len(gateway.responses) == before

            await gateway.text(update(job_id, 2, "done", "Friday at six."))
            assert len(gateway.responses) == before + 1
            assert "Friday at six." in gateway.responses[-1][1][0][1]
            await gateway.text(update(job_id, 2, "done", "Friday at six."))
            assert len(gateway.responses) == before + 1
        finally:
            await gateway.stop()

    asyncio.run(scenario())


def test_gateway_changed_action_needs_a_fresh_yes_and_keeps_both_action_revisions(monkeypatch):
    monkeypatch.setenv("REALTIME_CONFIRM_ACTIONS", "1")

    async def scenario():
        gateway = Gateway()
        await gateway.start()
        try:
            await gateway.text("Book a flight on Friday.")
            await gateway.tool_call("c1", {"request": "Book a flight on Friday."}, expect=False)
            assert not any("toolCall" in message for message in gateway.sent)
            held = gateway.results[-1][1]
            assert held["status"] == "needs_confirmation"
            read_back = held["read_back"]
            gateway.push(
                {"type": "response_started"},
                {"type": "output_transcript_delta", "delta": read_back},
                {"type": "response_finished"},
            )
            await gateway.idle(lambda: gateway.bridge.confirmation.asked)

            await gateway.text("Yes.")
            await gateway.tool_call("c2", {"request": "Book a flight on Friday."})
            first = gateway.last_call()
            assert first["args"] == {"request": "Book a flight on Friday."} and first["revision"] == 1
            job_id = first["job_id"]
            await gateway.tool_result("c2", {"status": "working", "result": "Started."})

            await gateway.text("Actually, book it for Saturday.")
            await gateway.tool_call(
                "c3", {"request": "Book a flight on Saturday.", "job_id": job_id}, expect=False)
            assert gateway.last_call() == first
            held = gateway.results[-1][1]
            assert held["status"] == "needs_confirmation" and held["job_id"] == job_id
            gateway.push(
                {"type": "response_started"},
                {"type": "output_transcript_delta", "delta": held["read_back"]},
                {"type": "response_finished"},
            )
            await gateway.idle(lambda: gateway.bridge.confirmation.asked)

            await gateway.text("Yes.")
            # The model may omit job_id when retrying the read-back request.
            await gateway.tool_call("c4", {"request": "Book a flight on Saturday."})
            second = gateway.last_call()
            assert second["job_id"] == job_id and second["revision"] == 2
            assert second["args"] == {"request": "Book a flight on Saturday."}
            await gateway.tool_result("c4", {"status": "working", "result": "Started."})
            assert gateway.bridge.tracker.version(job_id, 1).status == "working"
            assert gateway.bridge.tracker.version(job_id, 2).status == "working"
        finally:
            await gateway.stop()

    asyncio.run(scenario())


def test_running_note_carries_job_identity_for_the_model():
    messages = [
        {"role": "assistant", "content": "Checking.", "tool_calls": [
            {"id": "c1", "function": {"name": "delegate", "arguments": json.dumps({"request": "Check the weather."})}},
        ]},
        {"role": "tool", "tool_call_id": "c1", "content": json.dumps({
            "status": "queued", "result": "Queued.", "job_id": "job_x", "revision": 1,
        })},
        {"role": "user", "content": "Tell me a joke."},
    ]
    shown = bot_results.with_running(messages)
    assert "job_x" in shown[-1]["content"] and "revision 1" in shown[-1]["content"]
    assert bot_results.running(messages) == ["Check the weather."]
