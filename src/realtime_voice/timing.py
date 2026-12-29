"""Content-free latency and outcome counters for one call."""

import math
from collections import Counter


OUTCOMES = ("ok", "timeout", "missing_playback", "error")
DURATIONS = ("pause_to_transcript", "transcript_to_sentence", "sentence_to_pcm")
CLIENT_VALUES = ("gap_ms", "pcm_wait_ms", "play_delay_ms", "waited_ms")


def _number(value):
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value) or value < 0:
        return None
    return float(value)


def _percentile(values, fraction):
    if not values:
        return None
    ordered = sorted(values)
    position = (len(ordered) - 1) * fraction
    low = math.floor(position)
    high = math.ceil(position)
    if low == high:
        return round(ordered[low], 1)
    return round(ordered[low] + (ordered[high] - ordered[low]) * (position - low), 1)


def _summary(values):
    return {
        "count": len(values),
        "median": _percentile(values, 0.5),
        "p95": _percentile(values, 0.95),
        "max": round(max(values), 1) if values else None,
    }


class TimingStats:
    """Keep only fixed numeric timings and outcome names, never text or audio."""

    def __init__(self):
        self.outcomes = Counter()
        self.gaps_ms = []
        self.durations = {name: [] for name in DURATIONS}
        self.client_values = {name: [] for name in CLIENT_VALUES}

    def has_data(self):
        return bool(self.outcomes or self.gaps_ms or any(self.durations.values())
                    or any(self.client_values.values()))

    def record(self, name, seconds):
        if name not in self.durations:
            raise KeyError(name)
        value = _number(seconds * 1000)
        if value is not None:
            self.durations[name].append(value)

    def observe_client(self, payload):
        """Accept one content-free timing report; reject malformed values."""
        if not isinstance(payload, dict):
            return False
        outcome = payload.get("outcome")
        if outcome not in OUTCOMES:
            return False
        values = {}
        for key in CLIENT_VALUES:
            if key not in payload or payload[key] is None:
                continue
            value = _number(payload[key])
            if value is None:
                return False
            values[key] = value
        if outcome == "ok" and "gap_ms" not in values:
            return False
        self.outcomes[outcome] += 1
        if "gap_ms" in values:
            self.gaps_ms.append(values["gap_ms"])
        for key, value in values.items():
            if key != "gap_ms":
                self.client_values[key].append(value)
        return True

    def snapshot(self):
        return {
            "outcomes": dict(self.outcomes),
            "gap_ms": _summary(self.gaps_ms),
            "durations": {name: _summary(values) for name, values in self.durations.items()},
            "client": {name: _summary(values) for name, values in self.client_values.items()},
        }
