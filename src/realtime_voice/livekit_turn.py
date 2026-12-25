"""Use LiveKit v1-mini within the engine's existing turn timing policy."""

import logging
import threading
import time
from math import gcd, isfinite

import numpy as np
from scipy.signal import resample_poly
from speech_to_speech.VAD.smart_turn import SmartTurnAnalyzer, SmartTurnResult

logger = logging.getLogger(__name__)


class LiveKitTurnAnalyzer(SmartTurnAnalyzer):
    def __init__(self, **settings):
        from livekit.local_inference import EOT, EOT_THRESHOLDS

        super().__init__(**(settings | {"warmup": False}))
        self.detector = EOT()
        # LiveKit's default English threshold (about 0.25), also used for unlisted languages.
        self.livekit_threshold = EOT_THRESHOLDS["en"]
        self.lock = threading.Lock()
        self._predict_livekit(np.zeros(19200, dtype=np.float32), 16000)
        logger.info("LiveKit v1-mini turn detector ready")

    def _predict_livekit(self, audio, sample_rate):
        started = time.perf_counter()
        audio = audio[-round(1.2 * sample_rate):]
        if sample_rate != 16000:
            divisor = gcd(sample_rate, 16000)
            audio = resample_poly(audio, 16000 // divisor, sample_rate // divisor)
        pcm = np.rint(np.clip(audio * 32768, -32768, 32767)).astype(np.int16)
        with self.lock:
            probability = float(self.detector.predict(pcm))
        if not isfinite(probability):
            raise RuntimeError("LiveKit returned a non-finite end-of-turn probability")
        return SmartTurnResult(
            probability >= self.livekit_threshold, probability, (time.perf_counter() - started) * 1000
        )

    def predict(self, audio_array, *, sample_rate=16000):
        try:
            return self._predict_livekit(audio_array, sample_rate)
        except Exception:
            logger.exception("LiveKit v1-mini failed, using Smart Turn for this turn")
            return super().predict(audio_array, sample_rate=sample_rate)
