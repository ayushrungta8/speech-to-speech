"""Adjust the chat model's requests and keep tool code out of its speech."""

import json
import os
import re

from .bot_results import is_update, with_running
from .confirm import is_yes
from .sounds import OPEN, TAG, tidy

CODE = re.compile(r"[\[{]|<[\w/|｜]|```|\b\w+_\w+\(|\bdelegate\(|\btool_?(?:call|code)\b", re.I)
NOT_DONE = "Sorry, that did not go through. Could you ask me again?"
PASSING_ON = "Okay, I'm on it."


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


class FixedReply:
    """A streamed chat completion that says exactly one text."""

    def __init__(self, text):
        self.text = text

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

        return [ChatCompletionChunk.model_validate({
            "id": "read-back", "object": "chat.completion.chunk", "created": 0, "model": "read-back",
            "choices": [{"index": 0, "delta": delta, "finish_reason": reason}],
        }) for delta, reason in (({"role": "assistant", "content": self.text}, None), ({}, "stop"))]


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
        if self.stream and (text := pending_read_back(api_input)):
            return FixedReply(text)
        return request(self, with_running(api_input), optional_kwargs, client=client)

    def _iter_stream_events(self, api_response):
        return without_tool_code(stream(self, api_response), lambda: getattr(self, "answers_yes", False))

    Handler._build_extra_body = classmethod(_build_extra_body)
    Handler._request = _request
    Handler._iter_stream_events = _iter_stream_events
