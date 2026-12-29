"""Track background bot jobs with stable IDs, revisions and truthful results."""

from __future__ import annotations

import json
import re
import secrets
from dataclasses import dataclass, field

from . import bot_results, confirm

ACTIVE_STATUSES = {"queued", "working"}
OPEN_STATUSES = {"dispatched", *ACTIVE_STATUSES}
PROTOCOL_STATUSES = {
    "queued", "working", "done", "failed", "unknown", "not_sent", "needs_confirmation", "cancelled",
}
TERMINAL_STATUSES = {*PROTOCOL_STATUSES - ACTIVE_STATUSES, "superseded", "reported"}
DEFINITE_TERMINAL_STATUSES = {"done", "failed", "not_sent", "needs_confirmation", "cancelled"}

SUPERSEDED_RESULT = "This job revision was superseded by a newer request; do not announce it."
DUPLICATE_RESULT = "This job revision is already in progress; do not send it again."
_ID = re.compile(r"^[A-Za-z0-9_.:-]{1,100}$")


@dataclass
class Dispatch:
    job_id: str
    revision: int
    duplicate: bool = False
    payload: dict | None = None


@dataclass
class Version:
    revision: int
    request: str
    action: bool
    status: str = "dispatched"
    result: str = ""
    progress: str = ""
    reported: tuple = ()
    legacy_titles: set[str] = field(default_factory=set)

    @property
    def open(self):
        return self.status in OPEN_STATUSES

    @property
    def active(self):
        return self.status in ACTIVE_STATUSES


@dataclass
class Job:
    job_id: str
    versions: dict[int, Version] = field(default_factory=dict)
    latest: int = 0


def _normal(request):
    return " ".join(str(request).split()).casefold()


def _result_text(value):
    if value is None:
        return ""
    return value if isinstance(value, str) else json.dumps(value, ensure_ascii=False)


def _is_action(request):
    # Only plainly read-only lookups may be silently superseded. Anything
    # unclear is kept as an action so its real outcome is never discarded.
    return confirm.changes_something(request) or not confirm.is_lookup(request)


def decorate_tools(tools):
    """Add the optional revision hint to the delegate declaration without changing other tools."""
    decorated = []
    for tool in tools or ():
        if isinstance(tool, dict) and tool.get("name") == "delegate":
            tool = dict(tool)
            parameters = dict(tool.get("parameters") or {"type": "object"})
            properties = dict(parameters.get("properties") or {})
            if not properties:
                properties["request"] = {
                    "type": "string",
                    "description": "The user's request, translated faithfully.",
                }
            properties.setdefault("job_id", {
                "type": "string",
                "description": (
                    "Only to revise an existing background lookup: its job_id from the earlier delegate "
                    "result or running note. Omit for a new job or a changed action."
                ),
            })
            parameters.setdefault("type", "object")
            parameters["properties"] = properties
            tool["parameters"] = parameters
        decorated.append(tool)
    return decorated


def take_job_reference(arguments):
    """Remove model revision metadata from the bot request, returning (arguments, job_id)."""
    if not isinstance(arguments, dict) or "job_id" not in arguments:
        return arguments, None
    cleaned = {key: value for key, value in arguments.items() if key != "job_id"}
    reference = arguments.get("job_id")
    return cleaned, reference if isinstance(reference, str) and _ID.fullmatch(reference) else None


def _strip_prefix(text):
    stripped = str(text).lstrip()
    for prefix in bot_results.UPDATE_PREFIXES:
        if stripped.startswith(prefix):
            return stripped[len(prefix):].strip()
    return None


def _parse_update(text):
    body = _strip_prefix(text)
    if body is None:
        return None
    if body.startswith("{"):
        try:
            envelope = json.loads(body)
        except ValueError:
            envelope = None
        if not isinstance(envelope, dict) or "job_id" not in envelope:
            return {"structured": False, "invalid": True}
        job_id = envelope.get("job_id")
        status = envelope.get("status")
        revision = envelope.get("revision")
        if (
            not isinstance(job_id, str) or not _ID.fullmatch(job_id)
            or not isinstance(status, str) or status not in PROTOCOL_STATUSES
            or (revision is not None and (not isinstance(revision, int) or isinstance(revision, bool) or revision < 1))
        ):
            return {"structured": False, "invalid": True}
        request = envelope.get("request")
        return {
            "structured": True,
            "job_id": job_id,
            "revision": revision,
            "status": status,
            "result": _result_text(envelope.get("result")),
            "progress": _result_text(envelope.get("progress")),
            "request": request if isinstance(request, str) else "",
        }
    if ". Result: " not in str(text):
        return {"structured": False, "invalid": False}
    return {"structured": False, "invalid": False, "title": str(text).split(". Result: ", 1)[0]}


class JobTracker:
    """One gateway session's job ledger.

    Jobs are keyed by a stable ID chosen by the gateway. Engine call IDs are only
    pointers into that ledger and may change across a resumed connection.
    """

    def __init__(self, id_factory=None):
        self._jobs: dict[str, Job] = {}
        self._calls: dict[str, tuple[str, int]] = {}
        self._id_factory = id_factory or self._new_id

    @staticmethod
    def _new_id():
        return "job_" + secrets.token_urlsafe(9)

    def _next_id(self):
        while True:
            candidate = self._id_factory()
            if isinstance(candidate, str) and _ID.fullmatch(candidate) and candidate not in self._jobs:
                return candidate

    def _versions(self):
        for job in self._jobs.values():
            for revision in sorted(job.versions):
                yield job, revision, job.versions[revision]

    def dispatch(self, call_id, request, job_id=None):
        """Reserve a stable job ID and revision before the client receives the call."""
        request = str(request or "")
        job = self._jobs.get(job_id) if isinstance(job_id, str) else None
        if job is not None:
            for version in job.versions.values():
                if version.open and _normal(version.request) == _normal(request):
                    status = version.status if version.status in PROTOCOL_STATUSES else "working"
                    return Dispatch(
                        job.job_id, version.revision, duplicate=True,
                        payload={
                            "status": status,
                            "result": DUPLICATE_RESULT,
                            "job_id": job.job_id,
                            "revision": version.revision,
                        },
                    )
            # A new lookup revision makes older lookups stale. An action is never
            # silently superseded: its outcome may already matter, and a changed
            # action must go through confirmation before it reaches the client.
            for version in job.versions.values():
                if version.open and not version.action:
                    version.status = "superseded"
            revision = job.latest + 1
            version = Version(revision, request, _is_action(request))
            job.versions[revision] = version
            job.latest = revision
        else:
            # Unknown references (for example after a hard restart) start a fresh
            # job rather than letting a stale ID replace an unrelated record.
            stable_id = self._next_id()
            revision = 1
            version = Version(revision, request, _is_action(request))
            job = Job(stable_id, {revision: version}, revision)
            self._jobs[stable_id] = job
        self._calls[call_id] = (job.job_id, revision)
        return Dispatch(job.job_id, revision)

    def record_receipt(self, call_id, receipt):
        """Attach job metadata to a tool result and update its state."""
        reference = self._calls.get(call_id)
        if reference is None:
            return receipt
        job_id, revision = reference
        job = self._jobs.get(job_id)
        version = job.versions.get(revision) if job is not None else None
        if version is None:
            return receipt
        if version.status == "superseded":
            return {
                "status": "superseded",
                "result": SUPERSEDED_RESULT,
                "job_id": job_id,
                "revision": revision,
            }
        if isinstance(receipt, dict):
            payload = dict(receipt)
            raw_status = payload.get("status")
            if bot_results.is_working(payload):
                status = "working"
            elif isinstance(raw_status, str) and raw_status in PROTOCOL_STATUSES:
                status = raw_status
            elif raw_status is None:
                status = "done"
            else:
                status = "reported"
            result = _result_text(payload.get("result"))
            progress = _result_text(payload.get("progress"))
        else:
            payload = {"status": "done", "result": receipt}
            status, result, progress = "done", _result_text(receipt), ""
        if version.status in OPEN_STATUSES:
            version.status = status
            version.result, version.progress = result, progress
            version.reported = (status, result, progress)
        payload["job_id"] = job_id
        payload["revision"] = revision
        return payload

    def is_active_call(self, call_id):
        reference = self._calls.get(call_id)
        if reference is None:
            return False
        job = self._jobs.get(reference[0])
        version = job.versions.get(reference[1]) if job is not None else None
        return bool(version is not None and version.active)

    def has_active(self):
        return any(version.active for _, _, version in self._versions())

    def active_requests(self):
        return [version.request for _, _, version in self._versions() if version.active]

    def job(self, job_id):
        return self._jobs.get(job_id)

    def version(self, job_id, revision=None):
        job = self._jobs.get(job_id)
        if job is None:
            return None
        return job.versions.get(job.latest if revision is None else revision)

    def _format_update(self, job_id, revision, version, status, result, progress):
        short = bot_results.short_request(version.request) if version.request else job_id
        lead = f"{bot_results.UPDATE_PREFIXES[0]} Job {job_id} revision {revision}: {short} "
        detail = result.strip()
        progress = progress.strip()
        if status == "done":
            return lead + ("finished." + (f" Result: {detail}" if detail else ""))
        if status == "failed":
            return lead + ("failed." + (f" Result: {detail}" if detail else ""))
        if status == "not_sent":
            return lead + ("was not sent." + (f" Result: {detail}" if detail else ""))
        if status == "needs_confirmation":
            return lead + ("needs confirmation." + (f" Result: {detail}" if detail else ""))
        if status == "cancelled":
            return lead + ("was cancelled by the worker." + (f" Result: {detail}" if detail else ""))
        if status == "unknown":
            return lead + ("has an unknown outcome." + (f" Result: {detail}" if detail else ""))
        if status == "queued":
            note = progress or detail
            return lead + ("is queued and has not started yet." + (f" Progress: {note}" if note else ""))
        note = progress or detail
        return lead + ("is working." + (f" Progress: {note}" if note else ""))

    def _apply_update(self, job_id, revision, version, parsed):
        status = parsed["status"]
        result, progress = parsed["result"], parsed["progress"]
        fingerprint = (status, result, progress)
        if status in ACTIVE_STATUSES:
            if version.status in TERMINAL_STATUSES:
                return None
            if version.status == "working" and status == "queued":
                return None
            if version.status == status and version.reported == fingerprint:
                return None
            version.status, version.result, version.progress = status, result, progress
            version.reported = fingerprint
        else:
            if version.status in TERMINAL_STATUSES:
                if version.status == "unknown" and status in DEFINITE_TERMINAL_STATUSES:
                    version.status, version.result, version.progress = status, result, progress
                    version.reported = fingerprint
                else:
                    return None
            else:
                version.status, version.result, version.progress = status, result, progress
                version.reported = fingerprint
        return self._format_update(job_id, revision, version, status, result, progress)

    def _legacy_update(self, text, parsed):
        if parsed.get("invalid") or "title" not in parsed:
            return None if parsed.get("invalid") else str(text)
        title = parsed["title"]
        active = [
            (job.job_id, revision, version)
            for job, revision, version in self._versions()
            if version.open
        ]
        named = [
            item for item in active
            if title.endswith(": " + bot_results.short_request(item[2].request))
        ]
        # A report for a job already settled or superseded is a stale duplicate,
        # even when one unrelated job is open and would have taken the fallback.
        known = any(
            title.endswith(": " + bot_results.short_request(version.request))
            or title in version.legacy_titles
            for _, _, version in self._versions()
        )
        if not named and known:
            return None
        chosen = named[0] if named else (active[0] if len(active) == 1 else None)
        if chosen is not None:
            _, _, version = chosen
            version.status = "reported"
            version.result = str(text).split(". Result: ", 1)[1]
            version.reported = ("reported", version.result, "")
            version.legacy_titles.add(title)
            return str(text)
        return str(text)

    def update(self, text):
        """Process a bot update as it arrives, returning text for the model or None if stale."""
        parsed = _parse_update(text)
        if parsed is None:
            return str(text)
        if not parsed.get("structured"):
            return self._legacy_update(text, parsed)
        job_id = parsed["job_id"]
        job = self._jobs.get(job_id)
        if job is None:
            # A structured update after a hard reconnect can rehydrate the job
            # from the client's stable ID. Only updates from that point onward
            # can be ordered by this session.
            revision = parsed["revision"] or 1
            request = parsed.get("request") or ""
            version = Version(revision, request, _is_action(request), status="dispatched")
            job = Job(job_id, {revision: version}, revision)
            self._jobs[job_id] = job
        else:
            revision = parsed["revision"] if parsed["revision"] is not None else job.latest
            version = job.versions.get(revision)
            if version is None or version.status == "superseded":
                return None
        return self._apply_update(job_id, revision, version, parsed)
