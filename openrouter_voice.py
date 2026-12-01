"""Streaming OpenRouter voice turns with the gateway's background delegation."""

import asyncio
from collections import deque
import json

import httpx

if __package__:
    from .luna_subscription import VOICE_TRANSPORT_INSTRUCTIONS, first_sentence
else:
    from luna_subscription import VOICE_TRANSPORT_INSTRUCTIONS, first_sentence

class OpenRouterProtocolError(ValueError):
    """Provider response failed validation before any action was taken."""


MODEL = "google/gemini-3.1-flash-lite"
URL = "https://openrouter.ai/api/v1/chat/completions"
DELEGATE = {
    "type": "function",
    "function": {
        "name": "delegate",
        "description": (
            "Hand the caller's request to OpenMausBot for current facts, saved context, or tool use. "
            "It returns a background job receipt. The job result arrives later."
        ),
        "parameters": {
            "type": "object",
            "properties": {"acknowledgment": {
                "type": "string",
                "description": "One short spoken sentence about what you are checking for this request. Never give or guess a result here.",
            }},
            "required": ["acknowledgment"],
            "additionalProperties": False,
        },
    },
}


class OpenRouterSession:
    def __init__(self, instructions: str, client: httpx.AsyncClient):
        self.system = {"role": "system", "content": instructions + VOICE_TRANSPORT_INSTRUCTIONS
                       + " The delegate tool’s acknowledgment is spoken verbatim when the job starts. "
                         "Write it for this request and avoid repeating it while the result is pending."}
        self.client = client
        self.history = deque(maxlen=12)
        self.lock = asyncio.Lock()

    async def warm(self):
        # The gateway shares one HTTP connection pool across calls.
        pass

    async def close(self):
        pass

    async def request(self, action, text, job_id, on_delegate=None, on_speech=None, on_first_text=None):
        async with self.lock, asyncio.timeout(25):
            is_result = action == "result"
            if is_result:
                text = json.dumps({"event": "background_result", "job_id": job_id, "result": text},
                                  ensure_ascii=False)
            turn = [{"role": "user", "content": text}]
            try:
                answer, tool_call, played = await self.complete(turn, not is_result,
                                                                on_speech if is_result else None, on_first_text)
            except OpenRouterProtocolError:
                if is_result:
                    raise
                answer, tool_call, played = await self.complete(turn, True, None, on_first_text)
            if tool_call:
                if on_delegate is not None:
                    on_delegate()
                turn.extend([
                    {"role": "assistant", "content": None, "tool_calls": [tool_call]},
                    {"role": "tool", "tool_call_id": tool_call["id"],
                     "content": f"Background job {job_id} accepted. No result is available yet."},
                ])
                answer = json.loads(tool_call["function"]["arguments"])["acknowledgment"].strip()
            elif answer:
                turn.append({"role": "assistant", "content": answer})
            self.history.append(turn)
            if played:
                answer = answer.removeprefix(played).lstrip() if not tool_call else ""
            return answer, tool_call is not None

    async def complete(self, turn, allow_delegate, on_speech, on_first_text):
        system = self.system
        if not allow_delegate:
            system = {**system, "content": system["content"] + (
                " This turn is triggered by a completed background result. Speak the useful facts from "
                "the last message now. Earlier caller turns are context for the recap."
            )}
        messages = [system, *(msg for block in self.history for msg in block), *turn]
        request = {
            "model": MODEL,
            "provider": {"only": ["google-ai-studio"], "allow_fallbacks": False, "require_parameters": True},
            "messages": messages,
            "stream": True,
            "max_tokens": 400,
            "reasoning": {"effort": "minimal", "exclude": True},
            "tools": [DELEGATE],
            "tool_choice": "auto" if allow_delegate else "none",
        }
        answer = ""
        played = ""
        tool_id = ""
        tool_name = ""
        arguments = ""
        received_text = False
        finished = None
        for attempt in range(2):
            async with self.client.stream("POST", URL, json=request) as response:
                if attempt == 0 and response.status_code in {429, 500, 502, 503, 504}:
                    await asyncio.sleep(0.2)
                    continue
                response.raise_for_status()
                async for line in response.aiter_lines():
                    if not line.startswith("data:"):
                        continue
                    payload = line[5:].strip()
                    if payload == "[DONE]":
                        break
                    event = json.loads(payload)
                    if event.get("error"):
                        raise OpenRouterProtocolError("provider_stream_error")
                    for choice in event.get("choices", []):
                        finished = choice.get("finish_reason") or finished
                        delta = choice.get("delta") or {}
                        content = delta.get("content") or ""
                        if content:
                            if not received_text and content.strip():
                                received_text = True
                                if on_first_text is not None:
                                    on_first_text()
                            answer += content
                            if not played and on_speech is not None:
                                sentence = first_sentence(answer)
                                if sentence and on_speech(sentence):
                                    played = sentence
                        for call in delta.get("tool_calls") or []:
                            if call.get("index", 0) != 0:
                                continue
                            tool_id = call.get("id") or tool_id
                            function = call.get("function") or {}
                            tool_name += function.get("name") or ""
                            arguments += function.get("arguments") or ""
            break
        if finished not in {"stop", "tool_calls", "length"}:
            raise OpenRouterProtocolError("incomplete_stream")
        tool_call = None
        if finished == "tool_calls" and allow_delegate:
            try:
                fields = json.loads(arguments or "{}")
            except json.JSONDecodeError as error:
                raise OpenRouterProtocolError("invalid_tool_json") from error
            acknowledgment = fields.get("acknowledgment") if isinstance(fields, dict) else None
            if (not tool_id or tool_name != "delegate" or not isinstance(acknowledgment, str)
                    or not acknowledgment.strip() or len(acknowledgment) > 240):
                raise OpenRouterProtocolError("invalid_delegation")
            tool_call = {"id": tool_id, "type": "function",
                         "function": {"name": tool_name, "arguments": arguments or "{}"}}
        return answer.strip(), tool_call, played
