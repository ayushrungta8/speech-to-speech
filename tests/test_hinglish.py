"""Hinglish answers and requests in the confirmation step."""

import json

import pytest

from realtime_voice.confirm import Confirmation, agrees, changes_something, is_no, is_yes
from realtime_voice.llm_output import agreed_call

TASK = "Mark the Acme Health policy task as done."
CANCEL = "Cancel tomorrow's meeting."


@pytest.mark.parametrize("text", [
    "Haan.", "Haan, bhej do.", "Haan ji.", "Theek hai.", "Sahi hai.", "Haan, sahi hai.", "Bilkul.", "Kar do.",
    "Ok, kar do.", "Yes.", "Haan, chalega.", "हाँ", "Ji haan.", "Yes, please.", "Achha, theek hai.",
])
def test_plain_yes(text):
    assert is_yes(text)


@pytest.mark.parametrize("text", [
    "Nahi.", "Theek nahi hai.", "Haan, lekin subject change karo.", "Haan but kal bhejna.", "Sahi nahi hai.",
    "Priya ko bhej do.", "Ruko.", "Huh.", "Haan nahi.", "Kar do mat.", "Achha.", "Achha?",
])
def test_not_a_plain_yes(text):
    assert not is_yes(text)


@pytest.mark.parametrize("text", [
    "Nahi.", "Nahi, mat bhejo.", "Ruko.", "Rehne do.", "Mat karo.", "Galat hai.", "No.",
])
def test_no(text):
    assert is_no(text)


@pytest.mark.parametrize("text", [
    "Haan.", "Theek hai.", "Naam change karo.", "Navin ko bhejo.", "Natasha ko batao.",
])
def test_not_a_no(text):
    assert not is_no(text)


@pytest.mark.parametrize("text", [
    "Priya ko email bhej do.", "Priya ko mail karo ki main late hoon.", "Kal ki meeting cancel kar do.",
    "Mera alarm set kar do kal ke liye.", "Rohan ko bol do ki main nahi aa raha.",
    "Priya ko bata do main late hoon.", "Yeh file delete karo.", "Light band karo.", "Flight book karna.",
    "Shopping list mein doodh add kar do.", "Server restart karo.", "Calendar mein likh do.",
    "Send an email to Priya.", "Yeh email hatao.",
])
def test_changes(text):
    assert changes_something(text)


@pytest.mark.parametrize("text", [
    "Mujhe weather bata do.", "Mera calendar check kar do.", "Aaj ki meetings kya hain?",
    "Ek baat batao, router kaise kaam karta hai?", "Mujhe batao kal kya hai.", "Yeh email kya bol raha hai?",
    "Check karke bata do.", "Aaj kaise ho?", "Priya ka email aaya kya?", "Docker kya hota hai?",
    "Google pe search kar do iske baare mein.", "What is on my calendar?", "Mujhko bata do.",
])
def test_lookups(text):
    assert not changes_something(text)


@pytest.mark.parametrize("text", [
    "Haan bhai, sahi hai, kar do.", "Haan, maine confirm kar diya hai.", "Haan, usko mark kar do as done.",
    "Haan ji bilkul, kar do please.", "Arre haan yaar, kar do.", "Haan, sahi hai na, mark it as done.",
    "Yes, mark the task as done.", "Haan main bol raha hoon kar do.", "Haan bhai haan, kar do.",
    "Theek hai, kar do bhai.", "Haan, Acme Health task done kar do.",
])
def test_yes_in_a_natural_sentence(text):
    assert agrees(text, TASK)


@pytest.mark.parametrize("text", [
    "Nahi bhai, mat karo.", "Haan lekin kal karna.", "Haan, aur Globex wala bhi.", "Haan, Priya ko bhi bhej do.",
    "Haan par naam galat hai.", "Kya kar rahe ho?", "Haan, 5 baje kar do.", "Achha.", "Mark it.",
    "Sahi nahi hai.", "Haan, Rohan wala kar do.", "Kaun sa task?", "Haan, delete kar do.",
    "Ruko, abhi haan mat bolo.", "Haan, mujhe bhej do.", "Haan, pehle mujhe confirm karo.", "Yes, send it to me.",
])
def test_anything_new_is_not_a_yes(text):
    assert not agrees(text, TASK)


def test_cancel_may_mean_either():
    assert agrees("Haan, cancel kar do.", CANCEL)
    assert not agrees("Cancel kar do.", CANCEL)
    assert not agrees("Cancel karo yaar.", CANCEL)


@pytest.fixture
def held():
    confirmation = Confirmation()
    confirmation.user_said("Usko done mark kar do.")
    assert confirmation.check({"request": TASK}) is None
    confirmation.reply_finished(confirmation.read_back, False)
    return confirmation


def test_a_yes_sends_what_was_read_back(held):
    held.user_said("Haan bhai, sahi hai, kar do.")
    assert held.check({"request": "anything"})[0]["request"] == TASK


def test_an_unclear_yes_counts_when_the_same_request_returns(held):
    held.user_said("Haan bhai wahi jo tumne bataya kar do")
    assert not held.confirmed
    assert held.check({"request": TASK})[0]["request"] == TASK


def test_a_different_request_is_asked_again(held):
    held.user_said("Haan bhai Globex wala kar do")
    assert held.check({"request": "Mark the Globex task as done."}) is None


def test_no_drops_the_request(held):
    held.user_said("Nahi yaar, wo wala nahi")
    assert held.check({"request": TASK}) is None


def test_a_yes_before_the_question_was_heard_does_not_count(held):
    held.unheard_seconds = 5
    held.user_said("Haan bhai kar do usko")
    assert not held.confirmed
    assert held.check({"request": TASK}) is None


def call(answer, heard=None):
    question = f"Just to check. {TASK} Is that right?"
    return [
        {"role": "user", "content": "Usko done mark kar do."},
        {"role": "assistant", "content": None, "tool_calls": [
            {"id": "1", "type": "function", "function": {"name": "delegate", "arguments": json.dumps({"request": TASK})}}]},
        {"role": "tool", "tool_call_id": "1", "content": json.dumps({"status": "needs_confirmation", "read_back": question})},
        {"role": "assistant", "content": heard or question}, {"role": "user", "content": answer},
    ]


def test_an_agreed_request_is_sent_without_the_model():
    assert json.loads(agreed_call(call("Haan, kar do bhai.")))["request"] == TASK
    assert agreed_call(call("Haan, lekin Globex wala bhi.")) is None
    assert agreed_call(call("Haan.", heard="Just to")) is None
