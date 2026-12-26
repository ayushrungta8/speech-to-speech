"""Turn what is left of written style into words a voice can say."""

import re

# How people say these, where Kokoro guesses wrong. In its own sound notation.
SAY = {
    "OS": "ˌOˈɛs", "SYN": "sˈɪn", "ACK": "ˈæk", "NAT": "nˈæt", "QUIC": "kwˈɪk", "LAN": "lˈæn", "WAN": "wˈæn",
    "RAM": "ɹˈæm", "MAC": "mˈæk", "SIM": "sˈɪm", "JSON": "ʤˈAsən", "SQL": "sˈikwəl", "GUI": "ɡˈui", "SaaS": "sˈæs",
}
UNITS = {"ms": "milliseconds", "km": "kilometres", "kg": "kilograms", "GB": "gigabytes", "MB": "megabytes", "KB": "kilobytes",
         "TB": "terabytes", "GHz": "gigahertz", "MHz": "megahertz", "Mbps": "megabits per second", "Gbps": "gigabits per second"}
WORDS = re.compile(rf"\b({'|'.join(SAY)})\b(?!\()")


def plain(text):
    """Symbols and shorthand turned into words."""
    text = re.sub(r"https?://(?:www\.)?([^\s/]+)\S*", r"\1", text)
    text = re.sub(r"[*_`#]+", "", text)
    text = re.sub(r"\b(\d{1,3})\.(\d{1,3})\.(\d{1,3})\.(\d{1,3})(?:/\d+)?", r"\1 dot \2 dot \3 dot \4", text)
    text = re.sub(r"(?<=\d)\s*[–-]\s*(?=\d)", " to ", text)
    text = re.sub(r"~\s*(?=[\d$£€₹])", "about ", text)
    text = re.sub(rf"(?<=\d)\s?({'|'.join(UNITS)})\b", lambda m: " " + UNITS[m[1]], text)
    text = re.sub(r"\be\.g\.,?", "for example,", text)
    text = re.sub(r"\bi\.e\.,?", "that is,", text)
    text = re.sub(r"\s*(?:—|–|\s--?\s)\s*", ", ", text)
    text = re.sub(r"\s*\(([^()]*)\)", r", \1,", text)
    text = re.sub(r"\s*;\s*", ", ", text)
    text = re.sub(r"\s*(?:→|->|=>)\s*", " to ", text)
    text = re.sub(r"(?<=[A-Za-z])/(?=[A-Za-z])", " ", text)
    text = re.sub(r",\s*(?=[,.!?:])", "", text)
    return re.sub(r"\s+", " ", text).strip(" ,")


def speakable(text):
    text = plain(text)
    return WORDS.sub(lambda m: f"[{m[1]}](/{SAY[m[1]]}/)", text)
