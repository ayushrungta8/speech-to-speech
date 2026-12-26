"""Pause a spoken reply when the user talks, then resume it or give up the floor."""

import asyncio
import logging
import re
from collections import deque
from time import monotonic

import numpy as np

logger = logging.getLogger(__name__)
RATE = 24000
LEAD_SECONDS = 0.2
SLICE_BYTES = RATE // 20 * 2
SUSTAINED_SPEECH_SECONDS = 0.9
UNDECIDED_SECONDS = 2.5
CANCEL_SECONDS = 1.0
TRANSCRIPT_SECONDS = 15.0
# Marks audio that is not part of any reply.
FILLER = "filler"

ACKNOWLEDGMENT = "|".join((
    "i see", "got it", "all right", "of course", "makes sense",
    "ok", "okay", "yeah", "yep", "yup", "yes", "right", "alright", "sure", "cool", "nice", "great", "good", "gotcha",
    "m+", "m+ ?h+m+", "h+m+", "a+h+", "o+h+", "aha", "uh ?huh",
    "(?:theek|thik|sahi|accha|acha|achha) hai", "ha+n?", "ji", "ha+n ?ji", "accha", "acha", "achha", "theek", "thik", "sahi",
    "(?:ठीक|सही|अच्छा) है", "हाँ", "हां", "हा", "जी", "अच्छा", "ठीक", "सही", "हम्म+", "हूँ", "हूं",
))
ACKNOWLEDGMENTS = re.compile(rf"(?:{ACKNOWLEDGMENT})(?: (?:{ACKNOWLEDGMENT})){{0,3}}")


def is_acknowledgment(text):
    # Transcription often adds a stray question mark to a short "okay".
    words = " ".join(re.sub(r"[.,!?;:।\-…]", " ", text.lower()).split())
    return ACKNOWLEDGMENTS.fullmatch(words) is not None


class PacedPlayer:
    """Send speech just ahead of playback, so holding it back silences the client."""

    def __init__(self, send_audio, send_message):
        self.send_audio, self.send_message = send_audio, send_message
        self.queue = deque()
        self.ready = asyncio.Event()
        self.paused = False
        self.sending = False
        self.client_end = self.reply_end = 0.0
        self.sent = {}
        self.fade_in = self.fade_out = False

    def audio(self, pcm, item_id=None):
        for start in range(0, len(pcm), SLICE_BYTES):
            self.queue.append((pcm[start:start + SLICE_BYTES], item_id))
        if item_id not in (None, FILLER):
            self.sent.setdefault(item_id, 0)
        self.ready.set()

    def message(self, content):
        self.queue.append((content, None))
        self.ready.set()

    @property
    def playing(self):
        return self.sending or any(isinstance(item, bytes) for item, _ in self.queue) or monotonic() < self.client_end

    @property
    def replying(self):
        """Like playing, but a filler does not count."""
        return (self.sending or monotonic() < self.reply_end
                or any(isinstance(item, bytes) and item_id != FILLER for item, item_id in self.queue))

    def drop_filler(self):
        self.queue = deque(entry for entry in self.queue if entry[1] != FILLER)

    def unplayed_seconds(self):
        queued = sum(len(item) for item, _ in self.queue if isinstance(item, bytes)) / 2 / RATE
        return queued + max(0.0, self.client_end - monotonic())

    def pause(self):
        if not self.paused:
            self.paused = self.fade_out = True
            self.ready.set()

    def resume(self):
        if self.paused:
            self.paused = self.fade_out = False
            self.fade_in = True
            self.ready.set()

    def flush(self):
        """Drop unheard speech and return how much of each cut-off item was played, in ms."""
        unplayed = max(0.0, self.client_end - monotonic())
        cut_off = {item_id for item, item_id in self.queue if isinstance(item, bytes)}
        heard = {}
        for item_id, samples in reversed(self.sent.items()):
            seconds = samples / RATE
            if unplayed > 0 or item_id in cut_off:
                heard[item_id] = round(max(0.0, seconds - unplayed) * 1000)
            unplayed = max(0.0, unplayed - seconds)
        self.queue = deque(({"turnComplete": True}, None) for item, _ in self.queue
                           if isinstance(item, dict) and item.get("turnComplete"))
        self.sent, self.client_end, self.reply_end = {}, 0.0, 0.0
        self.paused = self.fade_in = self.fade_out = False
        self.ready.set()
        return heard

    def interrupt(self):
        heard = self.flush()
        # Clients drop buffered audio on this message, so it goes before anything newer.
        self.queue.appendleft(({"interrupted": True}, None))
        return heard

    @staticmethod
    def _ramp(pcm, start, end):
        samples = np.frombuffer(pcm, dtype=np.int16)
        return (samples * np.linspace(start, end, len(samples))).astype(np.int16).tobytes()

    async def run(self):
        while True:
            self.ready.clear()
            if not self.queue or (self.paused and not self.fade_out and isinstance(self.queue[0][0], bytes)):
                await self.ready.wait()
                continue
            ahead = self.client_end - monotonic() - LEAD_SECONDS
            if isinstance(self.queue[0][0], bytes) and ahead > 0:
                await asyncio.sleep(min(ahead, 0.02))
                continue
            item, item_id = self.queue[0]
            replay = self.fade_out
            if isinstance(item, dict) or not replay:
                self.queue.popleft()
            if isinstance(item, dict):
                await self.send_message(item)
                continue
            if self.fade_out:
                # Leave this slice queued so that resuming repeats the faded words.
                item, self.fade_out = self._ramp(item, 1, 0), False
            elif self.fade_in:
                item, self.fade_in = self._ramp(item, 0, 1), False
            seconds = len(item) / 2 / RATE
            self.client_end = max(self.client_end, monotonic()) + seconds
            if item_id != FILLER:
                self.reply_end = self.client_end
            if item_id not in (None, FILLER) and not replay:
                self.sent[item_id] = self.sent.get(item_id, 0) + len(item) // 2
            self.sending = True
            try:
                await self.send_audio(item)
            finally:
                self.sending = False


class Floor:
    """Decide what overlapping speech means before the engine can answer it."""

    registry = {}

    def __init__(self, player, generating, cancel):
        self.player, self.generating, self.cancel = player, generating, cancel
        self.turns = set()
        self.speaking = False
        self.reply_text = ""
        self.timer = None
        self.heard = None
        self.cancel_deadline = 0.0
        self.unplayed_seconds = 0.0
        self.service = self.conn_id = None
        self.filler = None
        self.open_turn, self.open_until = None, float("inf")

    def user_has_floor(self):
        """True from the first word until the engine has queued the answer or has nothing to answer."""
        return self.open_turn is not None and monotonic() < self.open_until

    def engine_busy(self):
        """True while the engine would refuse a reply. Its hidden tool follow-up does not count."""
        if self.service is None:
            return False
        state = self.service._state(self.conn_id)
        hidden = state.tool_followup_prefetch_request
        return state.in_response or bool(state.pending_response_keys - ({hidden.response_key} if hidden else set()))

    def busy(self):
        return self.player.replying or self.generating()

    def close(self):
        self._stop_timer()
        for key, floor in list(self.registry.items()):
            if floor is self:
                del self.registry[key]

    def _stop_timer(self):
        if self.timer is not None:
            self.timer.cancel()
            self.timer = None

    def _after(self, seconds, action):
        self._stop_timer()
        self.timer = asyncio.get_running_loop().call_later(seconds, action)

    def speech_started(self, turn_id):
        self.speaking = True
        if self.filler is not None:
            self.filler.cancel()
            self.player.drop_filler()
        self.unplayed_seconds = self.player.unplayed_seconds()
        if self.busy():
            self.turns.add(turn_id)
            self.player.pause()
            self._after(SUSTAINED_SPEECH_SECONDS, self._sustained)

    def speech_stopped(self, turn_id):
        self.speaking = False

    def _sustained(self):
        if self.speaking:
            self.yield_floor("sustained speech")
        else:
            self._after(UNDECIDED_SECONDS - SUSTAINED_SPEECH_SECONDS, self._undecided)

    def _undecided(self):
        # A late transcript can still take the floor after playback resumes.
        logger.info("Overlap: no transcript in time, resuming")
        self.player.resume()

    def resume(self, reason):
        logger.info("Overlap: resuming after %s", reason)
        self._stop_timer()
        self.player.resume()

    def yield_floor(self, reason):
        self._stop_timer()
        if not self.busy():
            self.player.resume()
            return
        logger.info("Overlap: yielding to %s", reason)
        self.heard = (self.heard or {}) | self.player.interrupt()
        self.reply_text = ""
        self.cancel_deadline = monotonic() + CANCEL_SECONDS
        self.cancel()

    def answers_question(self):
        return self.reply_text.rstrip().endswith(("?", "？"))

    def transcript(self, turn_id, text):
        """Return whether this transcript may reach the conversation."""
        if turn_id not in self.turns:
            return True
        if self.heard is None and not text.strip():
            self.resume("sound without words")
        elif self.heard is None and is_acknowledgment(text) and not self.answers_question():
            self.resume("a listener acknowledgment")
            return False
        elif text.strip():
            self.yield_floor("the user's words")
        return True


def install():
    """Let each call's Floor see speech and transcripts before the engine acts on them."""
    from openai.types.realtime import ConversationItemTruncateEvent
    from speech_to_speech.api.openai_realtime.service import RealtimeService
    from speech_to_speech.pipeline.events import (
        PartialTranscriptionEvent, SpeechStartedEvent, SpeechStoppedEvent, TranscriptionCompletedEvent,
        TranscriptionFailedEvent,
    )
    from speech_to_speech.pipeline.speculative_turns import TurnOutputHeld

    dispatch = RealtimeService.dispatch_pipeline_event

    def observe(service, conn_id, event):
        floor = Floor.registry.get(conn_id)
        if floor is None:
            return dispatch(service, conn_id, event)
        floor.service, floor.conn_id = service, conn_id
        if service._is_stale_turn_event(event):
            return dispatch(service, conn_id, event)
        if isinstance(event, PartialTranscriptionEvent) and floor.filler is not None:
            floor.filler.partial(event.delta)
        if isinstance(event, SpeechStartedEvent):
            floor.speech_started(event.turn_id)
            floor.open_turn, floor.open_until = event.turn_id, float("inf")
        elif isinstance(event, SpeechStoppedEvent):
            floor.speech_stopped(event.turn_id)
            # No duration means noise that is never transcribed.
            floor.open_until = monotonic() + (TRANSCRIPT_SECONDS if event.duration_s else 0)
        elif isinstance(event, TranscriptionFailedEvent):
            floor.resume("failed transcription")
        elif isinstance(event, TranscriptionCompletedEvent):
            if not floor.transcript(event.turn_id, event.transcript):
                event = event.model_copy(update={"transcript": ""})
            elif floor.heard is not None:
                state = service._state(conn_id)
                busy = state.in_response or state.response_pending
                if busy and monotonic() < floor.cancel_deadline:
                    raise TurnOutputHeld
                for item_id, played_ms in floor.heard.items():
                    service.handle_conversation_item_truncate(conn_id, ConversationItemTruncateEvent(
                        type="conversation.item.truncate", item_id=item_id, content_index=0, audio_end_ms=played_ms,
                    ))
                logger.info("Overlap: kept only heard speech for %d item(s)", len(floor.heard))
                floor.heard = None
                floor.turns.discard(event.turn_id)
        # The call only hears of a transcript once the reply starts, which is too late for a filler.
        if isinstance(event, TranscriptionCompletedEvent) and floor.filler is not None:
            text = event.transcript
            if text.strip() and not is_acknowledgment(text):
                floor.filler.final(text, event.turn_id)
        events = dispatch(service, conn_id, event)
        if isinstance(event, (TranscriptionCompletedEvent, TranscriptionFailedEvent)) and event.turn_id == floor.open_turn:
            floor.open_turn = None
        return events

    RealtimeService.dispatch_pipeline_event = observe
