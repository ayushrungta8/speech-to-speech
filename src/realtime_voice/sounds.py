"""The few human sounds a reply may contain, written as tags that the Chatterbox voices perform."""

import os
import re

ALLOWED = ("chuckle", "laugh", "sigh")
# Every tag in the voice model's vocabulary. The others change little, so they are dropped if a model writes one.
KNOWN = ALLOWED + (
    "advertisement", "angry", "clear throat", "cough", "crying", "dramatic", "fear", "gasp", "groan", "happy",
    "narration", "sarcastic", "shush", "sniff", "surprised", "whispering",
)
TAG = re.compile(rf"\[({'|'.join(KNOWN)})\]\s?", re.I)
# A tag that may still be arriving.
OPEN = re.compile(r"\[[a-z ]{0,13}$", re.I)
INSTRUCTION = (
    "\n\nYour voice can make three sounds: [chuckle], [laugh] and [sigh]. Write one only where a person would "
    "really make it. Most replies need none, and a reply never has more than one. Chuckle or laugh only at something "
    "funny, in the middle of a sentence and never at its start or end: Well, [chuckle] it had too many unresolved "
    "expenses. Never laugh at bad news, a problem, money worries or the user. Sigh only in sympathy, at the start: "
    "[sigh] I'm really sorry to hear that. Never write any other tag or use brackets for anything else, never put a "
    "tag in a delegate request, and never mention the tags."
)


def enabled(voice=None):
    """Liora is a different speech model, which has no tags."""
    return os.environ.get("REALTIME_SOUNDS") == "1" and voice != "liora"


def tidy(text):
    """Keep the first allowed tag and drop the rest. Text already returned never changes as more arrives."""
    kept = not enabled()

    def each(tag):
        nonlocal kept
        if kept or tag[1].lower() not in ALLOWED:
            return ""
        kept = True
        return tag[0].lower()
    return TAG.sub(each, text)


def hidden(text):
    """The words alone, for captions."""
    return TAG.sub("", re.sub(rf"\s*{TAG.pattern}(?=[.,!?]|$)", "", text, flags=re.I))
