"""Hold requests that change something until the user confirms what was heard."""

import json
import os
import re

VERBS = (
    "send|resend|delete|remove|erase|wipe|cancel|buy|purchase|pay|publish|unsubscribe|uninstall|install|overwrite|"
    "reset|restart|reboot|shut ?down|kill|deploy|merge|submit|refund|donate|invite|reschedule|revoke|disable|format"
)
# Also nouns or everyday words, so these only count where an instruction starts.
OPENERS = (
    "email|mail|message|text|call|ring|phone|book|order|post|tweet|transfer|schedule|forward|reply|respond|tell|notify|"
    "move|rename|share|change|update|edit|add|create|make|write|save|sign|accept|decline|approve|reject|push|commit|"
    "turn|switch|set|put|give|run|replace|clear|empty|upload|drop|close|stop|withdraw|sell|subscribe|renew|block|mark"
)
HINGLISH = os.environ.get("REALTIME_REPLY") == "hinglish"
HINDI = (
    r"bhej\w*|hata(?:o|do|na|de|ke|kar)?|mita\w*|kharid\w*|(?:rakh|daal|dal|likh) (?:do|dena|dijiye|de)|"
    r"(?<!check )(?<!search )(?<!compare )(?<!explain )(?<!read )(?<!find )(?<!summarise )(?<!summarize )kar ?(?:do|dena|dijiye|de|dijiyega)|"
    r"(?:e-?mail|mail|message|msg|text|call|phone|book|order|schedule|post|add|save|update|change|share|forward|reply|"
    r"transfer|edit|move|approve|reject|accept|create|rename|sign|set|on|off|band|chalu|pay) kar(?:o|na|ke|wa\w*|iye|iyega|)|"
    r"(?<!mujh )(?<!hum )\bko (?:\w+ ){0,2}(?:bata|bol|keh)(?:o|na| do| dena| de)"
)
RISKY = re.compile(rf"\b(?:{VERBS}|{HINDI})\b", re.I)
RISKY_OPENER = re.compile(
    r"(?:^|[,;:]\s*|\b(?:and|then|to|please|also|just|now|or|can you|could you|will you|would you|i want you to)\s+)"
    rf"(?:{OPENERS})\b(?! me (?:about|what|who|when|where|why|how|if|the|a|more|which)\b)", re.I,
)
HOW_TO = re.compile(rf"\bhow (?:to|do i|do you|can i|would i|does one|should i)\s+(?:{VERBS}|{OPENERS})\b", re.I)
LEAD = r"(?:(?:um+|uh+|so|well|okay|ok|hey|please|now|and|also|then|just|yes|yeah|no|can you|could you|will you|would you|let me know|i want you to)[\s,]+)*"
QUESTION = re.compile(
    rf"{LEAD}(?:what|what's|who|who's|whose|when|when's|where|where's|which|why|how|how's|is|are|was|were|did|do|does|has|have|had|am|"
    r"any|tell me (?:about|what|who|when|where|why|how|if|the|a|more|which))\b", re.I,
)
LOOKUP = re.compile(
    rf"{LEAD}(?:check|look|find|search|see|show|list|read|get|fetch|research|summari[sz]e|compare|explain|describe|"
    r"tell me|report|identify|determine|calculate|convert|translate|recall|remember when|provide|give me|answer|suggest|recommend|brainstorm|think of|come up with|verify|confirm whether)\b", re.I,
)
HARMLESS = re.compile(
    rf"{LEAD}(?:(?:set|start|stop|pause) (?:a|an|the|my) [\w\s-]*(?:timer|alarm)\b.*|"
    r"(?:hang up|end (?:the|this) call|goodbye|bye|never ?mind|stop|wait|pause|continue|carry on|go on|keep going)[\w\s]{0,20})[.!?]*", re.I,
)

YES_WORDS = (
    "yes|yeah|yep|yup|ya|sure|ok|okay|correct|right|exactly|absolutely|definitely|perfect|confirmed?|please|do it|do that|"
    "send it|go ahead|go for it|that's it|(?:that's|that is|it's|it is|you're) (?:right|correct|fine|good)|sounds good|please do|"
    "all good|looks good|of course|"
    "ha+n|ha+n ?ji|ji|ji ha+n|bilkul|sahi|sahi hai|theek|theek hai|thik hai|thik|ek ?dum|chalega|"
    "kar ?do|kar ?de|kar ?dena|karo|bhej ?do|bhej ?de|bhejo|haa+|हाँ|हां|जी|सही|ठीक|है|बिल्कुल"
)
YES = re.compile(rf"(?:(?:um+|uh+|m+|oh|ah|ac+h+a+) )*(?:{YES_WORDS})(?: (?:{YES_WORDS}))*")
NO = re.compile(r"(?:(?:um+|uh+|oh|ah) )*(?:no|nope|nah|don't|do not|cancel|never ?mind|stop|wrong|forget it|leave it|nahi+n?|nahin|nai|na|mat|ruko|ruk|rehne do|chh?odo|galat|abhi nahi+n?|नहीं|मत)\b")

_YES_SIGN = re.compile(r"\b(?:ha+n+|haa+|yes|yeah|yep|yup|ok|okay|sure|correct|right|bilkul|sahi|theek|thik|exactly|"
                       r"(?:kar|bhej|bata|laga|hata|rakh) ?(?:do|de|dena|dijiye)|karo|bhejo|go ahead|do it|send it)\b|हाँ|हां")
_FIRM_YES = re.compile(r"\b(?:ha+n+|haa+|yes|yeah|yep|yup|bilkul|exactly)\b|हाँ|हां")
_NOT_YES = re.compile(r"\b(?:nahi+n?|nahin|nai|mat|no|nope|not|don't|do not|never|galat|wrong|ruko|ruk|wait|rehne|chh?odo|"
                      r"but|lekin|magar|par|instead|balki|bajay|except|sirf|only|change|badlo|badal|baad|later|agar|if|kya|kyun|kyon|kaun|"
                      r"kab|kaise|kahan|what|why|who|when|which|how|aur|and|also|bhi|plus)\b|नहीं|मत|लेकिन")
_AROUND = set("ha haan han haa yes yeah yep yup ok okay sure correct right bilkul sahi theek thik exactly ji sir hai h he hain ho hoga "
              "kar karo kardo karna karke do de dena dijiye karde bhej bhejo bhejdo go ahead it that this is please pls bhai yaar arre are arey "
              "achha accha acha oh um uh hmm to toh na hi main maine mene mai bola bol raha rahi hoon hun hu keh kaha "
              "rha chalo chal ab abhi jaldi usko use isko ise ye yeh wo woh vo usse the a i i'm said already confirm confirmed diya dia done "
              "kiya tha thi all good fine perfect of course just ek dum ekdum baat wahi vahi jo laga lagao mark as set".split())


def agrees(text, question):
    """True for a yes in natural words. Anything new, such as another name, number or condition, is not a yes."""
    if is_yes(text):
        return True
    said, asked = _plain(text), set(_plain(question).split())
    words = said.split()
    if not _YES_SIGN.search(said) or _NOT_YES.search(said) or len(words) > 20:
        return False
    # "Cancel kar do" may mean the cancelling itself or giving up on it.
    if re.search(r"\b(?:cancel|stop|band|delete)\b", said) and not _FIRM_YES.search(said):
        return False
    return all(word in _AROUND or word in asked for word in words)


def leans_yes(text):
    said = _plain(text)
    return _FIRM_YES.search(said) is not None and _NOT_YES.search(said) is None


def same_request(one, other):
    """True when two wordings ask for the same thing: the same numbers and names, and mostly the same words."""
    def names(text):
        return {w.lower() for w in re.findall(r"(?<=\s)[A-Z][\w'-]*|\S*[\d@]\S*", " " + text.strip()[1:])}
    a, b = set(_plain(one).split()), set(_plain(other).split())
    return bool(a and b) and names(one) == names(other) and len(a & b) >= 0.7 * len(a | b)


# The closing "Is that right?" lasts about this long, so the request itself was heard.
MAX_UNHEARD_SECONDS = 1.2
INSTRUCTION = (
    "\n\nCall delegate straight away with the user's request as one short, complete sentence of at most about fifteen words. Give only the action itself, such as Mark the insurance task as done: no background, nothing about what the user has already done, and never tell the bot that. Keep every name, number and "
    "detail exactly as you understood it, and add nothing the user did not say. The user's words come from speech "
    "recognition, which can mishear names and unusual words. Anything that changes something is read back to the user "
    "for you, so never ask for that confirmation yourself. "
    "For such a request, call delegate without saying anything first: an acknowledgment would sound as if it were already "
    "happening. This overrides the rule about a spoken sentence before the first tool call. After the user confirms, "
    "say one short sentence with the call as usual. A delegate result of needs_confirmation means nothing has been "
    "sent or done. If the user then says yes, call delegate again with the same request. If they correct it, call delegate "
    "with the whole corrected request. If they say no, say you have left it. Never say that something was sent, failed or is waiting for a card in chat unless a delegate result or update says so."
)


def _plain(text):
    text = text.lower().replace("’", "'")
    return " ".join(re.sub(r"[.,!?;:।\-…\"]", " ", text).split())


def _letters(text):
    return re.sub(r"[\W_]+", "", text.lower())


def is_yes(text):
    return YES.fullmatch(_plain(text)) is not None


def is_no(text):
    return NO.match(_plain(text)) is not None


def changes_something(text):
    """True when the words clearly ask for a change, not when they only mention one."""
    for part in re.split(r"(?<=[.!?;])\s+", HOW_TO.sub("how ", text.strip())):
        if not part or HARMLESS.fullmatch(part):
            continue
        asks_only = QUESTION.match(part) and not re.search(
            rf"\b(?:and|then)\s+(?:then\s+|please\s+)?(?:{VERBS}|{OPENERS})\b", part, re.I)
        if not asks_only and (RISKY.search(part) or RISKY_OPENER.search(part)):
            return True
    return False


def instructs(text):
    """True when a lookup also gives an order, rather than only naming an action such as a refund."""
    return re.search(rf"(?:[,;:]|\b(?:and|then|to|or))\s+(?:then\s+|please\s+)?(?:{VERBS}|{OPENERS}|{HINDI})\b",
                     HOW_TO.sub("how ", text), re.I) is not None


def is_lookup(text):
    """True when every sentence is plainly a question or a lookup."""
    parts = [part for part in re.split(r"(?<=[.!?;])\s+", text.strip()) if part.strip()]
    return bool(parts) and all(QUESTION.match(p) or LOOKUP.match(p) or HARMLESS.fullmatch(p) for p in parts)


def spoken(request):
    """The request as it is read back: only the way it refers to the user changes."""
    text = request.strip().rstrip(".!")
    for pattern, word in ((r"\bthe user's\b", "your"), (r"\bthe user is\b", "you are"), (r"\bthe user has\b", "you have"),
                          (r"\bthe user wants\b", "you want"), (r"\bthe user\b", "you")):
        text = re.sub(pattern, word, text, flags=re.I)
    text = text[:1].upper() + text[1:]
    return f"एक बार confirm कर लूँ. {text}. सही है?" if HINGLISH else f"Just to check. {text}. Is that right?"


class Confirmation:
    """Track one call's unconfirmed request and the words the client may see."""

    def __init__(self):
        self.held = None
        self.read_back = ""
        self.asked = False
        self.confirmed = False
        self.unheard_seconds = 0.0
        self.risky_words = False
        self.screen = False
        self.words = ""
        self.words_shown = False
        self.stray_words = False
        self.about_update = False
        self.bot_asked = False
        self.answering_bot = None
        self.lapsed = False
        self.maybe = None

    def lapse(self):
        """Give up on a question nobody answered. A later yes must not revive it."""
        self.drop()
        self.lapsed = True

    def drop(self):
        self.held, self.asked, self.confirmed = None, False, False

    def take_screen(self):
        screen, self.screen = self.screen, False
        return screen

    def user_said(self, text):
        """Note the user's words. Return whether the client may see them now."""
        self.answering_bot = text if self.bot_asked else None
        self.bot_asked = self.about_update = False
        self.maybe = None
        correcting = self.held is not None
        if correcting:
            if self.asked and self.unheard_seconds <= MAX_UNHEARD_SECONDS and agrees(text, self.read_back):
                self.confirmed = True
                return False
            if is_yes(text):
                # Said too early to have heard the whole question, so it is asked again.
                self.confirmed, self.screen = False, True
                return False
            if self.asked and self.unheard_seconds <= MAX_UNHEARD_SECONDS and leans_yes(text):
                # It sounds like a yes with extra words. If the model then asks for the same thing again, it was one.
                self.maybe = self.held
            self.drop()
        if not is_yes(text):
            self.lapsed = False
        self.words, self.risky_words = text, changes_something(text)
        if self.answering_bot is not None and (is_yes(text) or is_no(text)):
            self.risky_words = False
        # A yes that confirms nothing may still make the model promise something.
        self.screen = self.risky_words or correcting or (is_yes(text) and self.answering_bot is None)
        self.words_shown = not self.risky_words
        return self.words_shown

    def withdrawal(self):
        """Words that take back an unconfirmed request the client has already seen."""
        if not self.stray_words:
            return None
        self.stray_words = False
        return " Ignore what I asked earlier but did not confirm."

    def check(self, arguments):
        """Return (arguments to send, words to show first), or None to hold the request."""
        name = next((key for key, value in arguments.items() if isinstance(value, str)), None)
        request = arguments.get(name, "").strip() if name else ""
        if self.held is None and self.maybe is not None and same_request(request, self.maybe):
            self.held, self.confirmed = self.maybe, True
        if self.held is not None and self.confirmed:
            held, prefix = self.held, "Confirmed: " if self.stray_words else ""
            self.drop()
            self.stray_words = self.risky_words = self.lapsed = False
            return {**arguments, name or "request": held}, prefix + held
        answer = self.answering_bot
        if answer is not None and self.held is None and not self.lapsed and (is_yes(answer) or is_no(answer) or not (self.risky_words or changes_something(request))):
            return arguments, None
        plain = is_lookup(request) or is_lookup(self.words)
        if self.held is None and not self.risky_words and is_lookup(self.words) and is_lookup(request) and not instructs(request):
            # Asking what went wrong with a refund or an email does not ask for one.
            return arguments, self.withdrawal()
        if self.held is None and plain and not self.risky_words and not changes_something(request):
            return arguments, self.withdrawal()
        self.stray_words = self.stray_words or self.words_shown
        self.held, self.asked, self.confirmed = request or "do what you just asked", False, False
        self.read_back = spoken(self.held)
        return None

    def result(self):
        return json.dumps({"status": "needs_confirmation", "done": False, "read_back": self.read_back})

    def reply_finished(self, said, interrupted):
        if self.held is not None and said.strip():
            # A yes answers the last thing said, so any other speech closes the question.
            self.asked = not interrupted and _letters(self.read_back) in _letters(said)
        self.bot_asked = self.about_update and said.rstrip().endswith(("?", "？"))
