"""Local, bounded memory for resuming a long discussion.

Everything here is deterministic text work: keep the recent exchange word for word,
summarize earlier turns into short lists, and use local word search with neighbouring
turns to bring back the original exchange around objections and later corrections.
No model call is made.
"""

from collections import Counter
import math
import re
from dataclasses import dataclass

RECENT_CHARS = 60000
MAX_RECENT_WORDS = 48
MAX_RECENT_CHARS = 600
MAX_MEMORY_CHARS = 18000

MAX_CLAIMS = 8
CLAIM_CHARS = 240
MAX_OBJECTIONS = 6
OBJECTION_CHARS = 280
MAX_CORRECTIONS = 6
CORRECTION_CHARS = 280
MAX_QUESTIONS = 4
QUESTION_CHARS = 240
MAX_SOURCES = 10
SOURCE_CHARS = 520
MAX_NOTES = 2
NOTE_CHARS = 320
MAX_RETRIEVED_TURNS = 9
RETRIEVED_CHARS = 360

_WORD = re.compile(r"[\w\u0900-\u097f]+", re.UNICODE)
_SENTENCE = re.compile(r"(?<=[.!?।])\s+|\n+")
_STOP = {
    "a", "about", "after", "again", "all", "also", "am", "an", "and", "any", "are", "as", "at", "be",
    "because", "been", "before", "being", "but", "by", "can", "could", "did", "do", "does", "doing",
    "done", "for", "from", "get", "got", "had", "has", "have", "he", "her", "here", "him", "his", "how",
    "i", "if", "in", "into", "is", "it", "its", "just", "know", "like", "me", "more", "most", "my", "no",
    "not", "now", "of", "on", "one", "only", "or", "other", "our", "out", "over", "own", "really", "right",
    "said", "same", "say", "see", "she", "should", "so", "some", "such", "than", "that", "the", "their",
    "them", "then", "there", "these", "they", "thing", "think", "this", "those", "through", "to", "too",
    "under", "up", "very", "want", "was", "way", "we", "well", "were", "what", "when", "where", "which",
    "while", "who", "why", "will", "with", "would", "you", "your",
    "hai", "hain", "tha", "thi", "the", "ka", "ki", "ke", "ko", "se", "mein", "me", "main", "yeh", "ye",
    "woh", "wo", "toh", "bhi", "aur", "kya", "kuch", "ek", "is", "us", "un", "apne", "aap", "tum", "hum",
    "sab", "bahut", "liye", "kar", "karna", "raha", "rahi", "ho", "hoon", "tha", "thi", "na", "bhai",
}
_OBJECTION = re.compile(
    r"\b(?:but|however|actually|wait|hold on|disagree|objection|object|wrong|incorrect|not true|no|"
    r"that'?s not|that is not|i don'?t think|i do not think|on the contrary|contradict|"
    r"lekin|magar|nahi+|nahin|galat|ruko|ruk|matlab|par)\b",
    re.IGNORECASE,
)
_CORRECTION = re.compile(
    r"\b(?:actually|correction|correct that|to correct|i meant|i mean|rather|i was wrong|wrong about|"
    r"mistake|sorry|update|let me correct|scratch that|not\s+\w+(?:\s+\w+){0,3}\s+but|no|"
    r"galat|nahi+|nahin|badal|badlo|galti|maaf)\b",
    re.IGNORECASE,
)
_FILLER = re.compile(
    r"^(?:okay|ok|right|sure|yes|yeah|haan|achha|achcha|hmm+|theek hai|got it|i see)[\s.!,]*$",
    re.IGNORECASE,
)
_NUMBER = re.compile(r"\b\d[\d,.%]*\b|\b(?:one|two|three|four|five|ten|twenty|hundred|thousand|million|billion)\b", re.IGNORECASE)


@dataclass
class Turn:
    index: int
    role: str  # "user" or "assistant"
    text: str


def _turns(topic):
    out = []
    for index, item in enumerate(topic.get("transcript") or [], 1):
        if not isinstance(item, dict):
            continue
        role = item.get("role")
        if role not in {"user", "bot", "assistant"}:
            continue
        text = item.get("text")
        if not isinstance(text, str) or not text.strip():
            continue
        out.append(Turn(index, "user" if role == "user" else "assistant", text.strip()))
    return out


def _tokens(text):
    return {
        word for word in _WORD.findall(text.casefold())
        if word not in _STOP and (len(word) > 1 or word.isdigit())
    }


def _sentences(text):
    return [part.strip() for part in _SENTENCE.split(text or "") if part.strip()]


def _clip(text, limit):
    text = " ".join(str(text).split())
    if len(text) <= limit:
        return text
    cut = text[:limit - 1].rsplit(" ", 1)[0].rstrip(" ,.;:")
    return (cut or text[:limit - 1]).rstrip() + "…"


def _speaker(role):
    return "User" if role == "user" else "You"


def recent_user_words(topic, limit=MAX_RECENT_WORDS, chars=MAX_RECENT_CHARS):
    """Bounded unique words from this topic's latest user turns, for local listener hints only."""
    if limit <= 0 or chars <= 0:
        return ""
    words, seen, total = [], set(), 0
    for turn in reversed(_turns(topic)):
        if turn.role != "user":
            continue
        for word in reversed(_WORD.findall(turn.text)):
            key = word.casefold()
            if key in seen or key in _STOP or (len(word) < 2 and not word.isdigit()):
                continue
            extra = len(word) + (2 if words else 0)
            if len(words) >= limit or total + extra > chars:
                return ", ".join(reversed(words))
            words.append(word)
            seen.add(key)
            total += extra
    return ", ".join(reversed(words))


def recent_exchange(topic, limit=RECENT_CHARS):
    """The most recent complete turns, word for word, fitting the character budget."""
    lines = [f"{_speaker(turn.role)}: {turn.text}" for turn in _turns(topic)]
    picked = []
    total = 0
    for line in reversed(lines):
        extra = len(line) + (1 if picked else 0)
        if total + extra > limit:
            if not picked and limit > 0:
                picked.append(line[-limit:])
            break
        picked.append(line)
        total += extra
    picked.reverse()
    return "\n".join(picked)


def _matching_sentences(turns, pattern, roles=None):
    found = []
    seen = set()
    for turn in turns:
        if roles and turn.role not in roles:
            continue
        before = None
        for sentence in _sentences(turn.text):
            if pattern.search(sentence):
                candidate = sentence
                # A very short agreement like "but no" is clearer with its neighbour.
                if len(candidate.split()) < 4 and before:
                    candidate = before + " " + candidate
                key = candidate.casefold()
                if key not in seen:
                    seen.add(key)
                    found.append({"index": turn.index, "role": turn.role, "text": candidate,
                                  "turn_tokens": _tokens(turn.text)})
            before = sentence
    return found


def _score(text_or_tokens, query_tokens, weights=None):
    tokens = text_or_tokens if isinstance(text_or_tokens, set) else _tokens(text_or_tokens)
    if not tokens or not query_tokens:
        return 0.0
    if weights is None:
        return float(len(tokens & query_tokens))
    return sum(weights.get(token, 1.0) for token in tokens & query_tokens)


def _idf_weights(turns):
    total = max(1, len(turns))
    frequency = Counter()
    for turn in turns:
        frequency.update(_tokens(turn.text))
    return {word: 1.0 + math.log((1 + total) / (1 + count)) for word, count in frequency.items()}


def _query_terms(topic, turns, objections, corrections):
    parts = [str(topic.get("topic") or "")]
    terms = topic.get("terms")
    if isinstance(terms, str):
        parts.append(terms)
    elif isinstance(terms, (list, tuple)):
        parts.extend(str(term) for term in terms)
    # Recent user words keep the follow-up thread in view.
    for turn in [turn for turn in turns if turn.role == "user"][-2:]:
        parts.append(turn.text[:1200])
    tokens = _tokens(" ".join(parts))
    for item in objections[:4] + corrections[:4]:
        tokens |= _tokens(item["text"])
    return tokens


def _claims(turns, query_tokens, weight_map, focus_tokens):
    candidates, seen = [], set()
    for turn in turns:
        if turn.role != "assistant":
            continue
        for sentence in _sentences(turn.text):
            stripped = sentence.strip()
            if not stripped or stripped.endswith("?") or _FILLER.match(stripped):
                continue
            tokens = _tokens(stripped)
            if len(tokens) < 3:
                continue
            key = _clip(stripped, 180).casefold()
            if key in seen:
                continue
            seen.add(key)
            score = _score(tokens, query_tokens, weight_map)
            score += 1.5 * _score(tokens, focus_tokens)
            if _NUMBER.search(stripped):
                score += 0.6
            # A small recency nudge, not enough to bury an early relevant claim.
            score += 0.4 * (turn.index / max(1, len(turns)))
            candidates.append((score, turn.index, stripped))
    candidates.sort(key=lambda item: (-item[0], item[1]))
    picked = candidates[:MAX_CLAIMS]
    picked.sort(key=lambda item: item[1])
    return [f"- [turn {index}] {_clip(text, CLAIM_CHARS)}" for _, index, text in picked]


def _important_items(found, query_tokens, weight_map, focus_tokens, limit, chars, latest_bonus=0.0):
    if not found:
        return []
    scored = []
    total = max(1, max(item["index"] for item in found))
    for item in found:
        score = _score(item["text"], query_tokens, weight_map)
        score += 1.5 * _score(item["text"], focus_tokens, weight_map)
        if chars:
            score += 0.3 * (item["index"] / total)
        scored.append([score, item])
    scored.sort(key=lambda pair: (-pair[0], pair[1]["index"]))
    picked = [item for _, item in scored[:limit]]
    # Never lose the very first objection or the most recent correction/update.
    earliest = min(found, key=lambda item: item["index"])
    latest = max(found, key=lambda item: item["index"])
    if not latest_bonus and earliest not in picked:
        picked[-1] = earliest
    if latest_bonus and latest not in picked:
        picked[-1] = latest
    # Remove accidental duplicates while keeping chronological order.
    unique = {id(item): item for item in picked}
    return sorted(unique.values(), key=lambda item: item["index"])


def _unanswered_questions(turns):
    questions, seen = [], set()
    all_turns = turns
    for position, turn in enumerate(all_turns):
        later = all_turns[position + 1:]
        if turn.role == "assistant":
            if any(other.role == "user" for other in later):
                continue
        else:
            if any(other.role == "assistant" for other in later):
                continue
        for sentence in _sentences(turn.text):
            if not sentence.rstrip().endswith("?"):
                continue
            key = sentence.casefold()
            if key in seen:
                continue
            seen.add(key)
            questions.append({"index": turn.index, "role": turn.role, "text": sentence})
    questions = questions[-MAX_QUESTIONS:]
    return [f"- [turn {item['index']}, {_speaker(item['role'])}] {_clip(item['text'], QUESTION_CHARS)}"
            for item in questions]


def _source_entry(source):
    if not isinstance(source, dict):
        if isinstance(source, str) and source.strip():
            return {"title": _clip(source, 120), "url": ""}
        return None
    title = source.get("title") or source.get("url") or ""
    url = source.get("url") or ""
    if not isinstance(title, str):
        title = str(title)
    if not isinstance(url, str):
        url = str(url)
    if not title.strip() and not url.strip():
        return None
    return {"title": _clip(title.strip() or url.strip(), 120), "url": url.strip()}


def _research_notes(topic):
    notes = []
    research = topic.get("research")
    if research is None:
        research = topic.get("research_notes") or topic.get("notes")
    if isinstance(research, list):
        for item in research:
            if isinstance(item, dict):
                text = item.get("text") or item.get("notes") or ""
                question = item.get("question") or item.get("query") or ""
                sources = item.get("sources") or item.get("links") or item.get("source") or []
                if isinstance(sources, (str, dict)):
                    sources = [sources]
                if not isinstance(text, str):
                    text = str(text)
                if not isinstance(question, str):
                    question = str(question)
                links = [entry for source in sources if (entry := _source_entry(source))]
                notes.append({"question": question.strip(), "text": text.strip(), "sources": links})
            elif isinstance(item, str):
                notes.append({"question": "", "text": item.strip(), "sources": []})
    return notes


def _sources_and_notes(topic, query_tokens, weight_map, focus_tokens):
    notes = _research_notes(topic)
    scored_sources = []

    def add_source(score, source):
        entry = _source_entry(source)
        if entry:
            scored_sources.append((score, entry))

    for note in notes:
        text = note["question"] + " " + note["text"][:2000]
        score = _score(text, query_tokens, weight_map) + 1.5 * _score(text, focus_tokens, weight_map)
        for source in note["sources"]:
            add_source(score, source)
    # Old topics have only the aggregate sources list.
    for source in topic.get("sources") or []:
        entry = _source_entry(source)
        score = 0.0
        if entry:
            words = _tokens((entry.get("title") or "") + " " + (entry.get("url") or ""))
            score = _score(words, query_tokens, weight_map) + _score(words, focus_tokens, weight_map)
        add_source(score, source)

    unique_sources = {}
    for score, entry in sorted(scored_sources, key=lambda pair: -pair[0]):
        key = entry["url"] or entry["title"]
        if key and key not in unique_sources:
            unique_sources[key] = (score, entry)
    sources = sorted(unique_sources.values(), key=lambda pair: -pair[0])[:MAX_SOURCES]
    source_lines = []
    for _, entry in sources:
        if entry["url"]:
            line = f"- {entry['title']} — {entry['url']}"
        else:
            line = f"- {entry['title']}"
        source_lines.append(_clip(line, SOURCE_CHARS))

    retrieved_notes = []
    note_scores = []
    for note in notes:
        text = note["question"] + " " + note["text"][:2000]
        score = _score(text, query_tokens, weight_map) + 1.5 * _score(text, focus_tokens, weight_map)
        if score > 0:
            note_scores.append((score, note))
    note_scores.sort(key=lambda pair: -pair[0])
    for _, note in note_scores[:MAX_NOTES]:
        sentences = _sentences(note["text"])
        best = sorted(
            enumerate(sentences),
            key=lambda pair: (-_score(pair[1], query_tokens | focus_tokens, weight_map), pair[0]),
        )[:2]
        best_text = " ".join(sentence for _, sentence in sorted(best, key=lambda pair: pair[0]))
        if not best_text:
            best_text = note["text"]
        links = " ".join(f"{entry['title']} — {entry['url']}" if entry["url"] else entry["title"]
                         for entry in note["sources"][:3])
        label = note["question"] or "Research note"
        line = f"- [{_clip(label, 90)}] {_clip(best_text, NOTE_CHARS)}"
        if links:
            line += f" (source: {_clip(links, 220)})"
        retrieved_notes.append(line)
    return source_lines, retrieved_notes


def _retrieve(turns, query_tokens, weight_map, objections, corrections, recent_index):
    if not turns:
        return []
    scores = {}
    for turn in turns:
        tokens = _tokens(turn.text)
        score = _score(tokens, query_tokens, weight_map)
        if _OBJECTION.search(turn.text):
            score += 1.0
        if _CORRECTION.search(turn.text):
            score += 1.0
        if recent_index is not None and turn.index < recent_index:
            score += 0.3
        scores[turn.index] = score

    centers = []
    by_index = {turn.index: turn for turn in turns}

    def add_center(index):
        if index in by_index and index not in centers:
            centers.append(index)

    # Guarantee the earliest relevant objection and the latest later correction have a window.
    ordered_objections = sorted(objections, key=lambda item: item["index"])
    ordered_corrections = sorted(corrections, key=lambda item: item["index"])
    if ordered_objections:
        add_center(ordered_objections[0]["index"])
    if ordered_corrections:
        add_center(ordered_corrections[-1]["index"])
    # Connect an objection to a later correction that shares its subject.
    for objection in ordered_objections:
        objection_tokens = _tokens(objection["text"])
        for correction in ordered_corrections:
            if correction["index"] > objection["index"] and objection_tokens & _tokens(correction["text"]):
                add_center(correction["index"])

    ranked = sorted(turns, key=lambda turn: (-scores.get(turn.index, 0.0), turn.index))
    for turn in ranked:
        if len(centers) >= 4:
            break
        if scores.get(turn.index, 0.0) <= 0:
            continue
        add_center(turn.index)

    wanted = set()
    for center in centers:
        for offset in (-1, 0, 1):
            index = center + offset
            if index in by_index:
                wanted.add(index)
    ordered = sorted(wanted)[:MAX_RETRIEVED_TURNS]

    # If there is still room, favour turns that are relevant over filler neighbours.
    if len(ordered) < MAX_RETRIEVED_TURNS:
        for turn in ranked:
            if len(ordered) >= MAX_RETRIEVED_TURNS:
                break
            if turn.index not in wanted and scores.get(turn.index, 0.0) > 0:
                wanted.add(turn.index)
                ordered.append(turn.index)
        ordered = sorted(set(ordered))[:MAX_RETRIEVED_TURNS]

    lines, previous = [], None
    for index in ordered:
        turn = by_index[index]
        if previous is not None and index != previous + 1:
            lines.append("...")
        lines.append(f"[turn {index}, {_speaker(turn.role)}] {_clip(turn.text, RETRIEVED_CHARS)}")
        previous = index
    return lines


def build_memory(topic):
    """Build the compact, bounded memory for a resumed discussion."""
    turns = _turns(topic)
    if not turns:
        return ""
    objections = _matching_sentences(turns, _OBJECTION, roles={"user"})
    corrections = _matching_sentences(turns, _CORRECTION, roles={"user", "assistant"})
    query_tokens = _query_terms(topic, turns, objections, corrections)
    weight_map = _idf_weights(turns)
    focus_tokens = set()
    for item in objections[:6] + corrections[:6]:
        focus_tokens |= _tokens(item["text"])
    focus_tokens |= _tokens(str(topic.get("topic") or ""))

    recent_start = None
    remaining = RECENT_CHARS
    for turn in reversed(turns):
        line_length = len(turn.text) + 10
        if remaining < line_length:
            recent_start = turn.index + 1
            break
        remaining -= line_length
    if recent_start is None:
        recent_start = turns[0].index

    claims = _claims(turns, query_tokens, weight_map, focus_tokens)
    source_lines, note_lines = _sources_and_notes(topic, query_tokens, weight_map, focus_tokens)
    objection_items = _important_items(objections, query_tokens, weight_map, focus_tokens,
                                       MAX_OBJECTIONS, OBJECTION_CHARS)
    correction_items = _important_items(corrections, query_tokens, weight_map, focus_tokens,
                                        MAX_CORRECTIONS, CORRECTION_CHARS, latest_bonus=1.0)
    objection_lines = [
        f"- [turn {item['index']}, {_speaker(item['role'])}] {_clip(item['text'], OBJECTION_CHARS)}"
        for item in objection_items
    ]
    correction_lines = []
    earlier_important = sorted(objection_items + [{"index": 0, "text": ""}], key=lambda item: item["index"])
    for item in correction_items:
        line = f"- [turn {item['index']}, {_speaker(item['role'])}] {_clip(item['text'], CORRECTION_CHARS)}"
        corrections_text = _tokens(item["text"])
        links = [other["index"] for other in earlier_important
                 if 0 < other["index"] < item["index"] and corrections_text & _tokens(other["text"])]
        if links:
            line += f" (corrects turn {links[-1]})"
        correction_lines.append(line)
    question_lines = _unanswered_questions(turns)
    retrieved_lines = _retrieve(turns, query_tokens, weight_map, objections, corrections, recent_start)

    sections = []
    if claims:
        sections.append("Claims:\n" + "\n".join(claims))
    if source_lines:
        sections.append("Sources:\n" + "\n".join(source_lines))
    if note_lines:
        sections.append("Research notes:\n" + "\n".join(note_lines))
    if objection_lines:
        sections.append("Objections:\n" + "\n".join(objection_lines))
    if correction_lines:
        sections.append("Corrections:\n" + "\n".join(correction_lines))
    if question_lines:
        sections.append("Unanswered questions:\n" + "\n".join(question_lines))
    if retrieved_lines:
        sections.append("Retrieved original exchange around relevant objections and corrections:\n" + "\n".join(retrieved_lines))
    text = "\n\n".join(sections)
    if len(text) > MAX_MEMORY_CHARS:
        text = text[:MAX_MEMORY_CHARS].rsplit("\n", 1)[0].rstrip()
    return text


def resume_context(topic, recent_limit=RECENT_CHARS):
    """The whole resume block: compact memory followed by the recent verbatim exchange."""
    memory = build_memory(topic)
    recent = recent_exchange(topic, recent_limit)
    parts = []
    if memory:
        parts.append("=== DISCUSSION MEMORY ===\n" + memory + "\n=== END OF DISCUSSION MEMORY ===")
    if recent:
        parts.append("Recent exchange, word for word:\n" + recent)
    return "\n\n".join(parts)
