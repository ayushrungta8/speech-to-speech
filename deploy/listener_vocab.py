"""Choose what words the one listener should expect.

The personal dictionary lives only in the local sqlite file and is read here, read-only.
Saved terms are ranked locally for the active topic, recent corrections and nearby words
so that a call never ships the whole dictionary to the model. Common technical terms and
the current topic always keep their own space.
"""

from difflib import SequenceMatcher
import logging
import re
import sqlite3
from contextlib import closing

log = logging.getLogger("listen")

MAX_TERMS = 80
MAX_TOPIC = 40
MAX_PERSONAL = 24
MAX_RECENT = 48
MAX_TERM_CHARS = 80
MAX_CHARS = 2600

_WORD = re.compile(r"[\w\u0900-\u097f]+", re.UNICODE)
_SMALL = {"a", "an", "and", "are", "as", "at", "be", "for", "in", "is", "it", "of", "on", "or", "the", "to", "with"}


def _clean(term):
    if not isinstance(term, str):
        term = str(term)
    return " ".join(term.replace("\x00", " ").split()).strip(" .;:")[:MAX_TERM_CHARS]


def parse_terms(value):
    """Turn a comma-separated string (or a list) into clean, unique terms."""
    if not value:
        return []
    parts = value if isinstance(value, (list, tuple)) else re.split(r"[,\n\r]+", str(value))
    out, seen = [], set()
    for part in parts:
        term = _clean(part)
        if not term:
            continue
        key = term.casefold()
        if key not in seen:
            seen.add(key)
            out.append(term)
    return out


def _tokens(term):
    return {word for word in _WORD.findall(term.casefold()) if word not in _SMALL and (len(word) > 1 or word.isdigit())}


def _stamp_key(value):
    if value is None:
        return (0, 0.0, "")
    try:
        return (1, float(value), "")
    except (TypeError, ValueError):
        return (1, 0.0, str(value))


def load_vocabulary(dictionary_uri):
    """Read active saved terms without changing the private local database.

    Shared-dictation files have a vocabulary table and a tombstones table. Older
    files may carry fewer columns, so inspect the schema instead of assuming one.
    """
    if not dictionary_uri:
        return []
    try:
        with closing(sqlite3.connect(dictionary_uri, uri=True, timeout=1)) as db:
            tables = {row[0] for row in db.execute("SELECT name FROM sqlite_master WHERE type='table'")}
            if "vocabulary" not in tables:
                return []
            columns = [row[1] for row in db.execute("PRAGMA table_info(vocabulary)")]
            if "term" not in columns:
                return []
            tombstones = set()
            if "vocabulary_tombstones" in tables:
                tombstone_columns = [row[1] for row in db.execute("PRAGMA table_info(vocabulary_tombstones)")]
                if "term" in tombstone_columns:
                    tombstones = {
                        _clean(row[0]).casefold()
                        for row in db.execute("SELECT term FROM vocabulary_tombstones")
                        if row[0] is not None and _clean(row[0])
                    }
            heard = "heard" if "heard" in columns else "'' AS heard"
            stamp_column = next(
                (name for name in ("updated_at", "updated", "modified_at", "created_at", "timestamp") if name in columns),
                None,
            )
            stamp = f'"{stamp_column}"' if stamp_column else "NULL"
            select = f"term, {heard}, {stamp} AS stamp"
            try:
                rows = list(db.execute(f"SELECT rowid, {select} FROM vocabulary ORDER BY rowid"))
                records = [(row[1], row[2], row[3], row[0]) for row in rows]
            except sqlite3.OperationalError:
                rows = list(db.execute(f"SELECT {select} FROM vocabulary"))
                records = [(row[0], row[1], row[2], index) for index, row in enumerate(rows)]
    except sqlite3.Error as error:
        log.warning("No saved dictionary: %r", error)
        return []

    active = []
    for term, heard_value, stamp_value, order in records:
        term = _clean(term)
        if not term or "\n" in str(term) or "\r" in str(term):
            continue
        key = term.casefold()
        if key in tombstones:
            continue
        heard_value = _clean(heard_value or "")
        active.append({
            "term": term,
            "heard": heard_value[:MAX_TERM_CHARS],
            "stamp": stamp_value,
            "order": order if isinstance(order, int) else 0,
        })

    if any(item["stamp"] not in (None, "") for item in active):
        active.sort(key=lambda item: (_stamp_key(item["stamp"]), item["order"]))
    else:
        active.sort(key=lambda item: item["order"])

    # One spelling per case-insensitive term, preferring an explicit correction.
    by_key = {}
    last = max(1, len(active) - 1)
    for index, item in enumerate(active):
        item["recency"] = index / last if len(active) > 1 else 1.0
        key = item["term"].casefold()
        previous = by_key.get(key)
        if previous is None:
            by_key[key] = item
            continue
        item_heard, previous_heard = bool(item["heard"]), bool(previous["heard"])
        if (item_heard and not previous_heard) or (
                item_heard == previous_heard and item["recency"] >= previous["recency"]):
            by_key[key] = item
    return sorted(by_key.values(), key=lambda item: (item["recency"], bool(item["heard"]), item["term"].casefold()))


def _overlap(term_tokens, seed_tokens):
    if not term_tokens or not seed_tokens:
        return 0.0
    shared = term_tokens & seed_tokens
    return sum(2.0 if len(word) >= 4 else 1.0 for word in shared)


def _substring_score(term, seeds):
    lower = term.casefold()
    term_tokens = _tokens(term)
    score = 0.0
    for seed in seeds:
        if len(seed) < 3:
            continue
        if lower in seed.casefold() or seed.casefold() in lower:
            score += 2.5
            continue
        for token in term_tokens:
            for other in _tokens(seed):
                if len(token) >= 3 and len(other) >= 3 and (token.startswith(other) or other.startswith(token)):
                    score += 1.5
                elif len(token) >= 4 and len(other) >= 4 and SequenceMatcher(None, token, other).ratio() >= 0.8:
                    score += 0.8
    return score


def _as_terms(value):
    if not value:
        return []
    return parse_terms(value if isinstance(value, str) else list(value))


def rank_vocabulary(vocabulary, topic_terms=(), recent_terms=()):
    """Score saved terms by active topic, recent corrections and nearby words."""
    topic = _as_terms(topic_terms)[:MAX_TOPIC]
    recent = _as_terms(recent_terms)[:MAX_RECENT]
    topic_keys = {term.casefold() for term in topic}
    topic_tokens = set().union(*(_tokens(term) for term in topic)) if topic else set()
    recent_tokens = set().union(*(_tokens(term) for term in recent)) if recent else set()

    # Recently corrected spellings and the words around them make nearby terms matter.
    corrections = sorted(
        (item for item in vocabulary if item.get("heard")),
        key=lambda item: (item.get("recency", 0.0), item["term"].casefold()),
        reverse=True,
    )
    nearby_tokens = set()
    for item in corrections[:8]:
        nearby_tokens |= _tokens(item["term"]) | _tokens(item.get("heard", ""))
    seeds = topic + recent + [item["term"] for item in corrections[:8]]

    ranked = []
    for item in vocabulary:
        term = item["term"]
        if term.casefold() in topic_keys:
            continue
        tokens = _tokens(term)
        score = 2.0 * item.get("recency", 0.0)
        if item.get("heard"):
            score += 3.0
        score += 3.0 * _overlap(tokens, topic_tokens)
        score += 2.5 * _overlap(tokens, recent_tokens)
        score += 1.5 * _overlap(tokens, nearby_tokens)
        score += _substring_score(term, seeds)
        ranked.append((score, item.get("recency", 0.0), term.casefold(), term))
    ranked.sort(key=lambda row: (-row[0], -row[1], row[2]))
    return [row[3] for row in ranked]


def select_terms(more, common, dictionary_uri, recent="", limit=MAX_TERMS):
    """Return the bounded, ordered word list for the listener prompt."""
    topic = parse_terms(more)[:MAX_TOPIC]
    common_terms = parse_terms(common)
    recent_terms = parse_terms(recent)[:MAX_RECENT]

    chosen, keys = [], set()

    def keep(term):
        term = _clean(term)
        key = term.casefold()
        if term and key not in keys:
            keys.add(key)
            chosen.append(term)
            return True
        return False

    for term in topic:
        keep(term)
    for term in common_terms:
        if len(chosen) >= limit:
            break
        keep(term)
    protected = len(chosen)

    vocabulary = load_vocabulary(dictionary_uri)
    ranked = rank_vocabulary(vocabulary, topic, recent_terms)
    slots = min(MAX_PERSONAL, max(0, limit - len(chosen)))
    personal_limit = min(slots, len(ranked))
    # Keep the ranked order, adding only terms that still fit the character budget.
    for term in ranked[:personal_limit]:
        if len(chosen) >= limit:
            break
        if sum(len(t) + 2 for t in chosen) + len(term) + 2 > MAX_CHARS:
            continue
        keep(term)

    # The topic always keeps its place; only personal terms are dropped for length.
    while sum(len(t) + 2 for t in chosen) > MAX_CHARS and len(chosen) > protected:
        chosen.pop()
    return chosen
