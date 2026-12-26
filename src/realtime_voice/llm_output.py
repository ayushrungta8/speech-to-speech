"""Adjust the chat model's requests and keep tool code out of its speech."""

import json
import os
import re

from .bot_results import is_update, with_running
from .confirm import HINGLISH, _letters, agrees, is_yes
from .sounds import OPEN, TAG, tidy

CODE = re.compile(r"[\[{]|<[\w/|｜]|```|\b\w+_\w+\(|\bdelegate\(|\btool_?(?:call|code)\b", re.I)
NOT_DONE = "Sorry, वो नहीं हो पाया. एक बार फिर से बता दो?" if HINGLISH else "Sorry, that did not go through. Could you ask me again?"
PASSING_ON = "ठीक है, मैं देखती हूँ." if HINGLISH else "Okay, I'm on it."


def clean(text):
    """Return the speakable text before any tool code, and whether there was some."""
    text = tidy(text)
    found = CODE.search(TAG.sub(lambda tag: "x" * len(tag[0]), text))
    return (text[:found.start()].rstrip(" `*"), True) if found else (text, False)


def without_tool_code(events, answers_yes=lambda: False):
    """Drop tool code that a model writes as words, and never let it pass as done.

    A confirmed request is acknowledged even when the model calls the tool without a word.
    """
    from speech_to_speech.LLM.base_openai_compatible_language_model import AssistantMessage, TextDelta, ToolCall

    seen, sent, blocked, message, spoke = "", 0, False, None, False

    def speakable(final):
        nonlocal sent, blocked
        text, found = clean(seen if final else OPEN.sub("", seen))
        blocked = blocked or found
        # The last word may be the start of tool code, so it waits for the next one.
        end = len(text) if final or found else max(text.rfind(" "), text.rfind("\n")) + 1
        piece, sent = text[sent:end], max(sent, end)
        return piece

    def finish(apology):
        nonlocal message
        text, _ = clean(seen)
        if blocked and apology:
            yield TextDelta(text=" " + NOT_DONE)
            text = f"{text} {NOT_DONE}".strip()
        if message is not None and text.strip():
            yield message if not blocked and text == seen else AssistantMessage(
                content=[message.content[0].model_copy(update={"text": text})])
        message = None

    for event in events:
        if message is not None:
            yield from finish(apology=not isinstance(event, ToolCall))
            seen, sent, blocked = "", 0, False
        if isinstance(event, TextDelta):
            if blocked:
                continue
            seen += event.text
            if piece := speakable(final=False):
                spoke = spoke or bool(piece.strip())
                yield TextDelta(text=piece)
        elif isinstance(event, AssistantMessage):
            if not blocked and (piece := speakable(final=True)):
                spoke = spoke or bool(piece.strip())
                yield TextDelta(text=piece)
            message = event
        else:
            if isinstance(event, ToolCall) and not spoke and answers_yes():
                spoke = True
                yield TextDelta(text=PASSING_ON)
                yield AssistantMessage(content=[{"type": "output_text", "text": PASSING_ON}])
            yield event
    if message is not None:
        yield from finish(apology=True)


def pending_read_back(messages):
    """The question to ask word for word when the newest result needs confirmation."""
    for message in reversed(messages):
        if message.get("role") == "tool":
            try:
                result = json.loads(message["content"])
            except (TypeError, ValueError):
                return None
            if isinstance(result, dict) and result.get("status") == "needs_confirmation":
                return result.get("read_back")
            return None
        content = message.get("content")
        if message.get("role") != "user" or not is_update(content):
            return None
    return None


def answers_yes(messages):
    """True when the user has just said a plain yes."""
    last = messages[-1] if messages else {}
    return last.get("role") == "user" and isinstance(last.get("content"), str) and is_yes(last["content"])


def agreed_call(messages):
    """The delegate call the user has just agreed to. Sending it does not wait for, or depend on, the model."""
    if not messages or messages[-1].get("role") != "user" or not isinstance(messages[-1].get("content"), str):
        return None
    said, index = "", len(messages) - 2
    while index >= 0 and messages[index].get("role") == "assistant" and not messages[index].get("tool_calls"):
        said = str(messages[index].get("content") or "") + said
        index -= 1
    if index < 0 or messages[index].get("role") != "tool":
        return None
    try:
        result = json.loads(messages[index]["content"])
    except (TypeError, ValueError):
        return None
    if not isinstance(result, dict) or result.get("status") != "needs_confirmation":
        return None
    question = result.get("read_back") or ""
    if _letters(question) not in _letters(said) or not agrees(messages[-1]["content"], question):
        return None
    for message in reversed(messages[:index]):
        for call in message.get("tool_calls") or ():
            if call.get("id") == messages[index].get("tool_call_id") and call["function"]["name"] == "delegate":
                return call["function"]["arguments"]
    return None


class FixedReply:
    """A streamed chat completion that says exactly one text."""

    def __init__(self, text, arguments=None):
        self.text, self.arguments = text, arguments

    def __await__(self):
        async def ready():
            return self
        return ready().__await__()

    async def __aenter__(self):
        return self

    async def __aexit__(self, *error):
        pass

    async def __aiter__(self):
        for chunk in self.chunks():
            yield chunk

    def __iter__(self):
        return iter(self.chunks())

    def chunks(self):
        from openai.types.chat import ChatCompletionChunk

        if self.arguments is not None:
            return [ChatCompletionChunk.model_validate({
                "id": "agreed", "object": "chat.completion.chunk", "created": 0, "model": "agreed",
                "choices": [{"index": 0, "delta": delta, "finish_reason": reason}],
            }) for delta, reason in (({"role": "assistant", "tool_calls": [{"index": 0, "id": "agreed", "type": "function", "function": {
                "name": "delegate", "arguments": self.arguments}}]}, None), ({}, "tool_calls"))]

        return [ChatCompletionChunk.model_validate({
            "id": "read-back", "object": "chat.completion.chunk", "created": 0, "model": "read-back",
            "choices": [{"index": 0, "delta": delta, "finish_reason": reason}],
        }) for delta, reason in (({"role": "assistant", "content": self.text}, None), ({}, "stop"))]


# The user's words arrive in English letters, and the model starts to copy that unless it is reminded each time.
SCRIPT = ("[Note, not said by the user] If the user has asked you to talk in English, reply fully in English until they ask to go "
          "back. Otherwise speak Hinglish, with every Hindi word in Devanagari, like यह घर के network में चलता है. "
          "Never write Hindi in English letters. Delegate requests stay in English.")


def with_script(messages):
    if not HINGLISH:
        return messages
    for index in range(len(messages) - 1, -1, -1):
        content = messages[index].get("content")
        if messages[index].get("role") == "user" and isinstance(content, str):
            return [*messages[:index], {**messages[index], "content": f"{content}\n\n{SCRIPT}"}, *messages[index + 1:]]
    return messages


def install():
    from speech_to_speech.LLM.chat_completions_language_model import ChatCompletionsApiModelHandler as Handler

    extra = json.loads(os.environ.get("INFERENCE_EXTRA_BODY") or "{}")
    if not isinstance(extra, dict):
        raise ValueError("INFERENCE_EXTRA_BODY must be a JSON object")
    build, request, stream = Handler._build_extra_body.__func__, Handler._request, Handler._iter_stream_events

    def _build_extra_body(cls, *args, **kwargs):
        return {**(build(cls, *args, **kwargs) or {}), **extra} or None

    def _request(self, api_input, optional_kwargs, *, client=None):
        self.answers_yes = answers_yes(api_input)
        if self.stream and (arguments := agreed_call(api_input)) is not None:
            self.answers_yes = True
            return FixedReply("", arguments)
        if self.stream and (text := pending_read_back(api_input)):
            return FixedReply(text)
        return request(self, with_script(with_running(api_input)), optional_kwargs, client=client)

    def _iter_stream_events(self, api_response):
        return without_tool_code(stream(self, api_response), lambda: getattr(self, "answers_yes", False))

    Handler._build_extra_body = classmethod(_build_extra_body)
    Handler._request = _request
    Handler._iter_stream_events = _iter_stream_events


def keep_hindi():
    """Stop the engine from dropping Hindi vowel signs, and end Hindi sentences where it looks for an end."""
    from speech_to_speech.LLM import utils

    utils.SPEECHABLE_PATTERN = re.compile(utils.SPEECHABLE_PATTERN.pattern.replace("[^", "[^\\u0900-\\u097f\\u200c\\u200d", 1))
    utils.SMART_PUNCT_TRANSLATION[ord("।")] = "."


keep_hindi()
