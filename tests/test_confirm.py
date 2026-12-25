import asyncio
import json

import pytest

from realtime_voice.bot_results import BUSY, OPENMAUS_WORKING, UNKNOWN, explain
from realtime_voice.confirm import changes_something, is_lookup, is_no, is_yes, spoken
from realtime_voice.gemini_live import GeminiSession
from realtime_voice.llm_output import PASSING_ON, answers_yes, clean, pending_read_back


@pytest.mark.parametrize("text", [
    "Delete all the files in the tiki waterfall folder.", "Send Priya an email saying I'll be late.", "Email Priya that the deal is off.",
    "Pay fifteen thousand to Rahul.", "Cancel my flight on Friday.", "Can you book a table for two?", "Check my calendar and add the dentist.",
    "What's on tomorrow? Delete the first one.", "Tell Rahul I quit.", "Please move the meeting to Friday.", "Look up the price, then buy it.",
    "Rahul ko paise bhej do.", "Yaar doctor ka appointment calendar mein daal do.", "Yes, delete them.", "Restart the server.",
    "Could you reply to him?", "Turn off the lights.", "Find the old backups and remove them.", "Post it on X.",
    "I want you to transfer the money.", "Find a folder named tiki and delete all files inside it.",
])
def test_changes_are_recognised(text):
    assert changes_something(text)


@pytest.mark.parametrize("text", [
    "What's on my calendar tomorrow?", "Look up who won the cricket match last night.", "Check my email.", "Did Priya reply to my message?",
    "Tell me about the sticky waterfall.", "How do I delete a branch in git?", "Any new messages?", "What's the latest news?",
    "Check the user's calendar for tomorrow morning and list all events with times.", "Find out which order arrived yesterday.",
    "Set a timer for five minutes.", "Hang up.", "Which AI model do you run on?", "Is the timer done?", "Summarize the last update.",
])
def test_lookups_go_straight_through(text):
    assert not changes_something(text) and is_lookup(text)


def test_unclear_requests_are_not_lookups():
    assert not any(map(is_lookup, ["The folder thing with Ravi.", "Kal meeting parso.", "Rahul fifteen thousand.", ""]))


@pytest.mark.parametrize("text", ["Yes.", "Yeah, that's right.", "Yes please, go ahead.", "Haan ji.", "Okay.", "Um, yes.", "Correct!", "हाँ"])
def test_plain_yes(text):
    assert is_yes(text)


@pytest.mark.parametrize("text", ["Yes, but to Riya.", "No.", "No, to Riya.", "Yes no wait.", "What?", "", "Not right.", "Right after lunch.", "Mm-hmm."])
def test_anything_else_is_not_a_yes(text):
    assert not is_yes(text)


def test_plain_no():
    assert is_no("No, leave it.") and is_no("Never mind.") and not is_no("Now is good.")


class Call:
    """Drive a bridge through whole turns and record what the client is sent."""

    def __init__(self, monkeypatch, enabled="1"):
        monkeypatch.setenv("REALTIME_CONFIRM_ACTIONS", enabled)
        self.sent, self.results, self.events_in, self.n = [], [], [], 0
        call = self

        class Engine:
            async def events(self):
                for event in call.events_in:
                    yield event

            async def submit_tool_result(self, call_id, output):
                call.results.append((call_id, json.loads(output)))

            async def cancel_response(self):
                pass

        class Client:
            async def send_json(self, message):
                call.sent.append(message)

        self.client = Client()
        self.bridge = GeminiSession(Engine(), {"inputAudioTranscription": {}, "outputAudioTranscription": {}})

    def run(self, *events):
        self.events_in = list(events)
        self.sent.clear()
        asyncio.run(self.bridge.send_events(self.client))
        return self.sent

    def reply(self, text="", request=None, words=None, interrupted=False):
        events = []
        if words is not None:
            events += [{"type": "speech_started"}, {"type": "transcript_completed", "transcript": words}]
        events.append({"type": "response_started"})
        if text:
            events.append({"type": "output_transcript_delta", "delta": text})
        if request is not None:
            self.n += 1
            events.append({"type": "tool_call", "call_id": f"c{self.n}", "name": "delegate",
                           "arguments": json.dumps({"request": request})})
        if interrupted:
            events.append({"type": "speech_started"})
        return self.run(*events, {"type": "response_finished"})

    def read_back(self):
        return self.reply(self.results[-1][1]["read_back"])

    def heard(self):
        return "".join(m["serverContent"]["inputTranscription"]["text"] for m in self.sent
                       if "inputTranscription" in m.get("serverContent", {}))

    def forwarded(self):
        return [c["args"]["request"] for m in self.sent if "toolCall" in m for c in m["toolCall"]["functionCalls"]]


def test_risky_request_reaches_the_bot_only_after_yes(monkeypatch):
    call = Call(monkeypatch)
    call.reply("Let me check.", "Delete all files in the sticky waterfall folder.", words="Delete all files in the tiki waterfall folder.")
    assert call.forwarded() == [] and call.heard() == ""
    assert call.results[-1][1]["status"] == "needs_confirmation"
    assert call.bridge.client_turns.pop() == ([], True, False)
    call.read_back()
    # The model may reword the request after the yes; the confirmed words are sent.
    call.reply(request="Delete everything.", words="Yes.")
    assert call.forwarded() == ["Delete all files in the sticky waterfall folder."] == [call.heard()]


def test_correction_is_read_back_again(monkeypatch):
    call = Call(monkeypatch)
    call.reply(request="Send Priya an email that I'm late.", words="Send Priya an email that I'm late.")
    call.read_back()
    call.reply(request="Send Riya an email that I'm late.", words="No, to Riya, not Priya.")
    assert call.forwarded() == [] and "Riya" in call.results[-1][1]["read_back"]
    call.read_back()
    call.reply(request="Send Riya an email that I'm late.", words="Yes, that's right.")
    assert call.forwarded() == ["Send Riya an email that I'm late."]
    assert call.heard().endswith("Confirmed: Send Riya an email that I'm late.")


def test_unconfirmed_request_never_rides_along_with_the_next_question(monkeypatch):
    call = Call(monkeypatch)
    call.reply(request="Delete the backups.", words="Delete the backups.")
    call.read_back()
    call.reply(request="Check the weather.", words="What's the weather?")
    assert call.forwarded() == ["Check the weather."] and call.heard() == "What's the weather?"
    # A later yes belongs to something else.
    call.reply(request="Delete the backups.", words="Yes.")
    assert call.forwarded() == []


def test_stray_yes_does_not_promise_an_expired_request(monkeypatch):
    call = Call(monkeypatch)
    call.reply(request="Cancel my flight.", words="Cancel my flight.")
    call.read_back()
    call.reply("Fine, thanks. Should I still cancel the flight?", words="How are you?")
    call.reply("Cancelling it now.", "Cancel my flight.", words="Yes.")
    assert call.forwarded() == [] and "Cancelling" not in json.dumps(call.sent)


def test_shown_but_unconfirmed_words_are_withdrawn(monkeypatch):
    call = Call(monkeypatch)
    call.reply(request="Delete the tiki folder.", words="The tiki folder should be gone.")
    call.read_back()
    call.reply(request="Check the weather.", words="What's the weather?")
    assert call.heard() == "What's the weather? Ignore what I asked earlier but did not confirm."


@pytest.mark.parametrize("ending", ["interrupted", "different"])
def test_yes_counts_only_after_the_whole_question(monkeypatch, ending):
    call = Call(monkeypatch)
    call.reply(request="Pay Rahul 15000.", words="Pay Rahul fifteen thousand.")
    if ending == "interrupted":
        call.reply(call.results[-1][1]["read_back"], interrupted=True)
    else:
        call.reply("Shall I pay Raul?")
    call.reply(request="Pay Rahul 15000.", words="Yes.")
    assert call.forwarded() == [] and len(call.results) == 2


def test_yes_long_before_the_question_ends_is_asked_again(monkeypatch):
    call = Call(monkeypatch)
    call.reply(request="Pay Rahul 15000.", words="Pay Rahul fifteen thousand.")
    call.read_back()
    call.bridge.audio_playback_until = 10**12
    call.reply(request="Pay Rahul 15000.", words="Yes.")
    assert call.forwarded() == []


def test_answers_to_the_bot_are_not_held(monkeypatch):
    call = Call(monkeypatch)
    call.bridge.confirmation.about_update = True
    call.reply("It wants to delete three files. Shall I allow it?")
    call.reply(request="Yes, delete the three files.", words="Yes.")
    assert call.forwarded() == ["Yes, delete the three files."] and call.heard() == "Yes."
    call.bridge.confirmation.about_update = True
    call.reply("Which Priya do you mean?")
    call.reply(request="Priya Sharma.", words="Priya Sharma.")
    assert call.forwarded() == ["Priya Sharma."]


def test_lookup_is_immediate_and_hold_is_opt_in(monkeypatch):
    call = Call(monkeypatch)
    call.reply("Let me look.", "Check the calendar for tomorrow.", words="What's on tomorrow?")
    assert call.forwarded() == ["Check the calendar for tomorrow."] and call.results == []
    call = Call(monkeypatch, enabled="0")
    call.reply(request="Delete it all.", words="Delete it all.")
    assert call.forwarded() == ["Delete it all."]


def test_premature_promise_is_not_spoken(monkeypatch):
    call = Call(monkeypatch)

    def said():
        return "".join(m["serverContent"]["outputTranscription"]["text"] for m in call.sent
                       if "outputTranscription" in m.get("serverContent", {}))
    call.reply("I'll pay Rahul now.", "Pay Rahul 15000.", words="Pay Rahul fifteen thousand.")
    assert said() == ""
    call.read_back()
    assert said() == "Just to check. Pay Rahul 15000. Is that right?"
    call.reply("I'll pay Rohan.", "Pay Rohan 15000.", words="No, Rohan.")
    assert said() == ""
    call.read_back()
    call.reply("On it.", "Pay Rohan 15000.", words="Yes.")
    assert said() == "On it."
    # A question back to the user is still spoken.
    call.reply("What should the email say?", words="Send Priya an email.")
    assert said() == "What should the email say?"


def test_a_plain_question_is_never_read_back(monkeypatch):
    call = Call(monkeypatch)
    call.reply(request="Good names for a black cat.", words="What's a good name for a black cat?")
    assert call.forwarded() == ["Good names for a black cat."]
    call.reply(request="Delete the cat photos.", words="What's a good name for a black cat?")
    assert call.forwarded() == []


def test_interrupted_hold_does_not_answer_twice(monkeypatch):
    call = Call(monkeypatch)
    call.reply(request="Delete it all.", words="Delete it all.", interrupted=True)
    assert not call.bridge.client_turns and call.forwarded() == []


def test_read_back_names_the_user_naturally():
    assert spoken("Send an email to Priya saying the user is late.") == (
        "Just to check. Send an email to Priya saying you are late. Is that right?")


def test_read_back_is_used_only_while_it_is_the_newest_thing():
    held = {"role": "tool", "content": json.dumps({"status": "needs_confirmation", "read_back": "Right?"})}
    assert pending_read_back([{"role": "user", "content": "x"}, held]) == "Right?"
    assert pending_read_back([held, {"role": "user", "content": "[OpenMausBot] still working"}]) == "Right?"
    assert pending_read_back([held, {"role": "user", "content": "[Mochi update] Ryan finished: x. Result: y"}]) == "Right?"
    assert pending_read_back([held, {"role": "user", "content": "yes"}]) is None
    assert pending_read_back([held, {"role": "assistant", "content": "Right?"}]) is None
    assert pending_read_back([{"role": "tool", "content": json.dumps({"result": OPENMAUS_WORKING})}]) is None


@pytest.mark.parametrize("code", [
    '{"type":"search","query":"latest news today"}', "[Tool call: set_timer(duration=5)]", "`get_news(category=\"general\")`",
    '<｜DSML｜ calls>', "<|tool_call>call:get_news{}", "<tool_code> delegate(task=\"x\")", "[OpenMausBot: fetching news]",
])
def test_tool_code_is_cut(code):
    assert clean("Let me check. " + code) == ("Let me check.", True)


def test_ordinary_speech_is_kept():
    for text in ("Use the new WebSocket() constructor.", "Five is < six.", "It's a well-known place (in Thailand)."):
        assert clean(text) == (text, False)


def _filter(*events):
    from realtime_voice.llm_output import without_tool_code

    return list(without_tool_code(iter(events)))


def test_stream_drops_tool_code_and_admits_it():
    base = pytest.importorskip("speech_to_speech.LLM.base_openai_compatible_language_model")
    raw = 'Let me check. {"type":"search"} Here is the news: all fine.'
    message = base.AssistantMessage(content=[{"type": "output_text", "text": raw}])
    out = _filter(*(base.TextDelta(text=raw[i:i + 3]) for i in range(0, len(raw), 3)), message)
    said = "".join(e.text for e in out if isinstance(e, base.TextDelta))
    assert said == "Let me check. Sorry, that did not go through. Could you ask me again?"
    assert out[-1].content[0].text == said


def test_stream_keeps_clean_text_and_real_tool_calls():
    base = pytest.importorskip("speech_to_speech.LLM.base_openai_compatible_language_model")
    raw = "Let me check that for you."
    message = base.AssistantMessage(content=[{"type": "output_text", "text": raw}])
    tool = base.ToolCall(item={"type": "function_call", "name": "delegate", "arguments": "{}", "call_id": "c"})
    out = _filter(base.TextDelta(text="Let me che"), base.TextDelta(text="ck that for you."), message, tool)
    assert "".join(e.text for e in out if isinstance(e, base.TextDelta)) == raw
    assert out[-2:] == [message, tool]
    # Stray code beside a real call is dropped without an apology.
    out = _filter(base.TextDelta(text="Checking. <tool_call>x"), message, tool)
    assert "".join(e.text for e in out if isinstance(e, base.TextDelta)).strip() == "Checking." and out[-1] == tool


FAILED_CHECK = (
    'Check what failed and why for the two recent actions: sending an email to Yeshvi about the security deposit refund '
    '(which returned "context deadline exceeded"), and sending a message to DevDesk about the new memory feature.'
)


def test_asking_what_failed_is_not_held(monkeypatch):
    call = Call(monkeypatch)
    call.reply("Let me check.", FAILED_CHECK, words="Can you check what failed and why it failed?")
    assert call.forwarded() == [FAILED_CHECK] and call.results == []


@pytest.mark.parametrize("request_text", [
    "Check what failed and resend the email.", "Check what failed, then pay the refund.", "Check what failed, delete the draft.",
    "Send the email again.",
])
def test_a_question_never_carries_an_order_the_user_did_not_give(monkeypatch, request_text):
    call = Call(monkeypatch)
    call.reply(request=request_text, words="Can you check what failed and why it failed?")
    assert call.forwarded() == [] and call.results[-1][1]["status"] == "needs_confirmation"


@pytest.mark.parametrize("unheard, sent", [(1.1, True), (1.6, False)])
def test_yes_may_overlap_only_the_closing_words(monkeypatch, unheard, sent):
    call = Call(monkeypatch)
    call.reply(request="Pay Rahul 15000.", words="Pay Rahul fifteen thousand.")
    call.read_back()
    call.bridge.confirmation.unheard_seconds = unheard
    assert call.bridge.confirmation.user_said("Yes.") is False
    assert call.bridge.confirmation.confirmed is sent


def test_errors_say_what_is_known():
    def error(text):
        return {"result": "Sorry, I ran into an error checking that: " + text, "approvalRequired": False}
    assert explain(error("context deadline exceeded")) == {"status": "unknown", "result": UNKNOWN, "approvalRequired": False}
    assert explain(error("bot is currently busy on another turn"))["result"] == BUSY
    assert explain(error("model overloaded"))["status"] == "failed"
    # A real answer that only mentions such an error, or has a status, is left alone.
    for answer in ({"result": "The log says context deadline exceeded."}, {"result": "Sent.", "status": "done"}, "text"):
        assert explain(answer) is answer


def _tool_response(bridge, response):
    async def answer():
        bridge.pending_tools.add("c1")
        await bridge.receive({"toolResponse": {"functionResponses": [{"id": "c1", "name": "delegate", "response": response}]}}, None)
    asyncio.run(answer())


@pytest.mark.parametrize("status, about_result", [("working", False), ("queued", False), ("done", True), ("unknown", True)])
def test_only_an_outcome_lets_the_next_answer_through(monkeypatch, status, about_result):
    call = Call(monkeypatch)
    _tool_response(call.bridge, {"result": "x", "status": status, "approvalRequired": False})
    assert call.bridge.confirmation.about_update is about_result
    assert call.bridge.working_receipt is (status == "working")


def test_a_silent_confirmed_request_is_acknowledged():
    base = pytest.importorskip("speech_to_speech.LLM.base_openai_compatible_language_model")
    from realtime_voice.llm_output import without_tool_code

    tool = base.ToolCall(item={"type": "function_call", "name": "delegate", "arguments": "{}", "call_id": "c"})

    def said(*events, yes=True):
        return "".join(e.text for e in without_tool_code(iter(events), lambda: yes) if isinstance(e, base.TextDelta))
    assert said(tool) == said(tool, tool) == PASSING_ON
    assert said(tool, yes=False) == ""
    assert said(base.TextDelta(text="Sending it now. "), tool) == "Sending it now. "
    assert answers_yes([{"role": "user", "content": "Yes."}])
    assert not answers_yes([{"role": "user", "content": "Yes."}, {"role": "tool", "content": "{}"}]) and not answers_yes([])


def test_another_question_after_the_read_back_makes_a_yes_unclear(monkeypatch):
    call = Call(monkeypatch)
    call.reply(request="Pay Rahul 15000.", words="Pay Rahul fifteen thousand.")
    call.read_back()
    call.bridge.confirmation.about_update = True  # An earlier request came back.
    call.reply("Ryan found three old files. Shall I delete them?")
    call.reply(request="Pay Rahul 15000.", words="Yes.")
    assert call.forwarded() == [] and call.results[-1][1]["status"] == "needs_confirmation"
    call.read_back()
    call.reply(request="Pay Rahul 15000.", words="Yes.")
    assert call.forwarded() == ["Pay Rahul 15000."]


def test_a_question_that_lapsed_cannot_be_revived_by_a_later_yes(monkeypatch):
    call = Call(monkeypatch)
    call.reply(request="Pay Rahul 15000.", words="Pay Rahul fifteen thousand.")
    call.read_back()
    call.bridge.confirmation.lapse()
    call.bridge.confirmation.about_update = True
    call.reply("The draft is ready. Want me to send it?")
    call.reply(request="Pay Rahul 15000.", words="Yes.")
    assert call.forwarded() == []
    call.read_back()
    call.reply(request="Pay Rahul 15000.", words="Yes.")
    assert call.forwarded() == ["Pay Rahul 15000."] and not call.bridge.confirmation.lapsed
