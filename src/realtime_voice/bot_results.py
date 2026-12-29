"""Read what the client reports about work it passed to a bot."""

import json

# Later results arrive as client turns that start with one of these.
UPDATE_PREFIXES = ("[Mochi update]", "[OpenMausBot]")
OPENMAUS_WORKING = "You are working on the request now. Nothing is done until the result comes back; do not guess it."
UNKNOWN = (
    "The bot was stopped before it reported back. The request may already have been carried out, so this is not a failure."
)
BUSY = "This bot is still working on an earlier request, so this new request was not sent. No other bot is busy."
# Errors that Mochi versions without a status field send as the result.
CUT_OFF = ("context deadline exceeded", "context canceled", "taking too long and will continue in chat")
REFUSED = "bot is currently busy on another turn"
INSTRUCTION = (
    "\n\nA delegate result or update can carry a status. For working, the request has started: do not guess the result. "
    "For queued, say in a few words that it will start after the current work. For not_sent, say it was not sent because "
    "this bot is still busy, and never blame a bot that the request only mentions. For unknown, or an update that says "
    "the outcome is unknown, say you do not know whether it went through and offer to check. Never call that a failure, "
    "and never offer to retry before checking, because the action could happen twice. "
    "A delegate result can carry a stable job_id and revision. To replace an earlier read-only lookup, call delegate "
    "again with that job_id and the complete revised request; do not use a job_id for unrelated work. A changed action "
    "is read back and needs a fresh yes, never an earlier yes. A superseded result is stale and must not be spoken. "
    "Say something was cancelled only when a result or update says the worker cancelled it. Concrete progress may be "
    "mentioned, but an unknown outcome stays unknown. "
    "Never read raw error text aloud, and never put it in a delegate request."
)

RUNNING = (
    "[Request status, not said by the user] Still running: {requests}. Each result will arrive on its own, so do not "
    "send a running request again unless the user asks for that. New requests can still be sent as usual."
)


def is_update(text):
    return str(text).lstrip().startswith(UPDATE_PREFIXES)


def is_working(response):
    return isinstance(response, dict) and (
        response.get("status") == "working" or response.get("result") == OPENMAUS_WORKING)


def is_receipt(response):
    """True when the work was accepted but has no outcome yet."""
    return is_working(response) or (isinstance(response, dict) and response.get("status") == "queued")


def explain(response):
    """Replace a raw error with what is actually known about the request."""
    if not isinstance(response, dict) or response.get("status") or not isinstance(response.get("result"), str):
        return response
    text = response["result"]
    if not (text.startswith("Sorry, I ran into an error") or CUT_OFF[-1] in text):
        return response
    if any(error in text for error in CUT_OFF):
        return {**response, "status": "unknown", "result": UNKNOWN}
    if REFUSED in text:
        return {**response, "status": "not_sent", "result": BUSY}
    return {**response, "status": "failed"}


def short_request(request):
    """Shorten a request the way Mochi names it in an update."""
    line = " ".join(request.split()).rstrip(".!?")
    return line if len(line) <= 80 else line[:79].rstrip() + "…"


def _running_details(messages):
    details, names, opened = {}, set(), {}
    for message in messages:
        content = message.get("content")
        for call in message.get("tool_calls") or ():
            try:
                arguments = json.loads(call["function"]["arguments"])
                details[call["id"]] = {
                    "request": str(arguments["request"]),
                    "job_id": arguments.get("job_id"),
                    "revision": arguments.get("revision"),
                }
            except (KeyError, TypeError, ValueError):
                continue
        if message.get("role") == "tool" and message.get("tool_call_id") in details:
            try:
                receipt = json.loads(content)
                accepted = is_receipt(receipt)
            except (TypeError, ValueError):
                accepted = False
                receipt = None
            if accepted:
                call_id = message["tool_call_id"]
                info = dict(details[call_id])
                if isinstance(receipt, dict):
                    info["job_id"] = receipt.get("job_id", info["job_id"])
                    info["revision"] = receipt.get("revision", info["revision"])
                opened[call_id] = info
                names.add(short_request(info["request"]))
        elif message.get("role") == "user" and isinstance(content, str) and is_update(content) and ". Result: " in content:
            title = content.split(". Result: ", 1)[0]
            named = [name for name in names if title.endswith(": " + name)]
            settled = [call_id for call_id, info in opened.items() if short_request(info["request"]) in named]
            # The words sent can differ from the model's. With one request open, there is no doubt which it was.
            if not named and len(opened) == 1:
                settled = list(opened)
            for call_id in settled[:1]:
                del opened[call_id]
    return list(opened.values())


def running(messages):
    """The requests a bot has accepted in this conversation and not yet reported on."""
    return [info["request"] for info in _running_details(messages)]


STILL_WORKING = (
    UPDATE_PREFIXES[0] + " Still working on: {requests}. There is no result yet. In one short sentence, tell the user that "
    "it is still running. Do not guess the result, how far it is or how long it will take, and do not ask anything."
)


def settle(text, jobs):
    """Forget the job that an update reports on. `jobs` holds the request of each open job."""
    if not is_update(text) or ". Result: " not in text:
        return
    title = text.split(". Result: ", 1)[0]
    named = [job for job, request in jobs.items() if title.endswith(": " + short_request(request))]
    # The words sent can differ from the model's. With one request open, there is no doubt which it was.
    for job in named[:1] or (list(jobs) if len(jobs) == 1 else []):
        del jobs[job]


def with_running(messages):
    """Add the running requests to the user's newest words, where a model weighs them against the new ask."""
    details = _running_details(messages)
    if not details:
        return messages
    labels = []
    for info in details:
        label = json.dumps(info["request"], ensure_ascii=False)
        if info.get("job_id"):
            revision = info.get("revision")
            suffix = f", revision {revision}" if revision is not None else ""
            label += f" (job_id {info['job_id']}{suffix})"
        labels.append(label)
    note = RUNNING.format(requests="; ".join(labels))
    for index in range(len(messages) - 1, -1, -1):
        content = messages[index].get("content")
        if messages[index].get("role") != "user" or not isinstance(content, str) or is_update(content):
            continue
        return [*messages[:index], {**messages[index], "content": f"{content}\n\n{note}"}, *messages[index + 1:]]
    return messages
