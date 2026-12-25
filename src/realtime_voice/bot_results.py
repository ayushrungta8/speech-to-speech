"""Read what the client reports about work it passed to a bot."""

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
    "Never read raw error text aloud, and never put it in a delegate request."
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
