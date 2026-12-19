from __future__ import annotations

import time
from collections import deque
from dataclasses import dataclass, field
from typing import Any, Deque, Dict, List, Optional

from .config import EMOTIONS, EMOTION_META, AppConfig


@dataclass
class UtteranceEvent:
    timestamp: float
    transcript: str
    emotion: str
    confidence: float
    source: str  # "meme-fast" | "ollama+ser" | "wav2vec2+audio" | "reflex (<100ms)" | "heuristic"
    reason: str
    meme_id: Optional[str] = None
    prosody: Dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict:
        return {
            "timestamp": round(self.timestamp, 2),
            "transcript": self.transcript,
            "emotion": self.emotion,
            "meme_id": self.meme_id,
            "confidence": round(self.confidence, 2),
            "source": self.source,
            "reason": self.reason,
            "prosody": self.prosody,
        }


class EmotionStateMachine:
    """
    Voice-First Multimodal Emotion State Machine (Pitch + Volume + Dialogue):
    - Live Acoustic Fast Path: smooth, hysteresis-guarded reactions to strong live volume & pitch cues
    - Smart Path (~0.5-1.2s): Whisper dialogue + pitch contour + volume + speaking pace via local Ollama
    - Manual override: instant pinning via dashboard or hotkeys 1-9
    """

    def __init__(self, config: AppConfig) -> None:
        self.config = config
        self.current_emotion: str = "neutral"
        self.current_meme: Optional[str] = None
        self.current_meme_effect: str = ""
        self.current_source: str = "init"
        self.current_confidence: float = 1.0
        self.current_reason: str = "Listening for voice..."
        self._last_switch_ts: float = time.monotonic()
        self._pending_emotion: Optional[str] = None
        self._pending_since: float = 0.0

        # EMA smoothed scores
        self.fast_scores: Dict[str, float] = {e: (1.0 if e == "neutral" else 0.0) for e in EMOTIONS}
        self.face_detected: bool = False
        self.face_signals: Dict[str, float] = {}
        self.recent_face_window: Deque[Dict[str, float]] = deque(maxlen=60)

        # Instant acoustic reflex window (<120ms scream/laugh/gasp reflexes)
        self.reflex_emotion: Optional[str] = None
        self.reflex_meme: Optional[str] = None
        self.reflex_effect: str = ""
        self.reflex_confidence: float = 0.0
        self.reflex_reason: str = ""
        self.reflex_expires_at: float = 0.0

        # Smart path override window (Meme Triggers + Wav2Vec2 SER + CUDA Whisper + Ollama)
        self.smart_emotion: Optional[str] = None
        self.smart_meme: Optional[str] = None
        self.smart_effect: str = ""
        self.smart_confidence: float = 0.0
        self.smart_reason: str = ""
        self.smart_source: str = ""
        self.smart_expires_at: float = 0.0

        # Manual lock
        self.manual_emotion: Optional[str] = None
        self.manual_meme: Optional[str] = None
        self.manual_effect: str = ""

        # Live Voice Telemetry (Volume + Pitch)
        self.audio_rms: float = 0.0
        self.recent_peak_rms: float = 0.0
        self.baseline_rms: float = 0.025
        self._last_reflex_log_ts: float = 0.0
        self.speaking_level: float = 0.0
        self.is_speaking: bool = False
        self.live_pitch_hz: float = 0.0
        self.baseline_pitch_hz: float = 150.0
        self.live_pitch_var: float = 0.0
        self.live_laugh_score: float = 0.0
        self.last_prosody: Dict[str, Any] = {}
        self.last_ser_scores: Dict[str, float] = {}
        self.last_latency_ms: float = 0.0

        # Status indicators
        self.camera_status: str = "disabled (voice mode)" if not config.camera_enabled else "starting"
        self.mic_status: str = "starting"
        self.whisper_status: str = "loading"
        self.ser_status: str = "loading"
        self.ollama_status: str = "checking"
        self.calibrating: bool = False

        # Recent dialogue + emotion detections
        self.history: Deque[UtteranceEvent] = deque(maxlen=25)

    def update_face(
        self,
        detected: bool,
        scores: Dict[str, float],
        signals: Dict[str, float],
    ) -> None:
        if not self.config.camera_enabled:
            return
        self.face_detected = detected
        self.face_signals = signals
        if detected and signals:
            self.recent_face_window.append(signals)

        alpha = max(0.05, min(0.45, float(self.config.face_smoothing)))
        for emotion in EMOTIONS:
            target = scores.get(emotion, 0.0)
            self.fast_scores[emotion] = (
                alpha * target + (1.0 - alpha) * self.fast_scores.get(emotion, 0.0)
            )
        self._recompute()

    def update_audio(
        self,
        rms: float,
        is_speaking: bool,
        prosody: Optional[Dict[str, Any]] = None,
        live_pitch_hz: float = 0.0,
        baseline_pitch_hz: float = 150.0,
        live_pitch_var: float = 0.0,
        baseline_rms: float = 0.025,
        recent_peak_rms: float = 0.0,
        live_laugh_score: float = 0.0,
    ) -> None:
        self.audio_rms = float(rms)
        if recent_peak_rms > 0.0:
            self.recent_peak_rms = float(recent_peak_rms)
        self.baseline_rms = float(max(0.010, baseline_rms))
        self.is_speaking = bool(is_speaking)
        self.live_pitch_hz = float(live_pitch_hz)
        self.baseline_pitch_hz = float(max(70.0, baseline_pitch_hz))
        self.live_pitch_var = float(live_pitch_var)
        self.live_laugh_score = float(0.45 * live_laugh_score + 0.55 * self.live_laugh_score)

        norm = min(
            1.0,
            max(0.0, (rms - self.config.mic_threshold * 0.5) / max(self.config.mic_threshold * 6.0, 0.05)),
        )
        self.speaking_level = (
            0.45 * norm + 0.55 * self.speaking_level if is_speaking else self.speaking_level * 0.72
        )
        if prosody:
            self.last_prosody = prosody

        # When camera is disabled, compute smooth live acoustic scores from pitch + volume
        if not self.config.camera_enabled:
            self._update_voice_fast_scores()
            self._recompute()

    def _update_voice_fast_scores(self) -> None:
        """
        Smoothly estimate live acoustic emotion hints from pitch & volume alone
        (only strong, clear vocal spikes trigger fast-path; nuanced states come from Whisper+Ollama).
        """
        raw: Dict[str, float] = {e: 0.0 for e in EMOTIONS}
        if not self.is_speaking or not self.config.voice_reactive_fast_path:
            raw["neutral"] = 1.0
        else:
            vol_ratio = self.audio_rms / max(0.015, self.baseline_rms)
            pitch_ratio = (
                self.live_pitch_hz / max(75.0, self.baseline_pitch_hz)
                if self.live_pitch_hz > 0.0
                else 1.0
            )
            pvar = self.live_pitch_var

            # Loud high-pitched spike -> surprised
            if vol_ratio > 2.2 and pitch_ratio > 1.25:
                raw["surprised"] = min(1.0, 0.50 + (vol_ratio - 2.2) * 0.25 + (pitch_ratio - 1.25) * 0.6)
            # Loud lower/intense voice -> angry
            elif vol_ratio > 2.3 and pitch_ratio <= 1.15:
                raw["angry"] = min(1.0, 0.48 + (vol_ratio - 2.3) * 0.25)
            # Lively, animated pitch modulation at healthy volume -> happy
            elif pvar > 0.22 and vol_ratio > 1.15 and pitch_ratio >= 1.05:
                raw["happy"] = min(1.0, 0.45 + (pvar - 0.22) * 1.4)
            # Very soft, low-pitched subdued voice -> sad
            elif 0.0 < pitch_ratio < 0.78 and vol_ratio < 0.65:
                raw["sad"] = min(1.0, 0.42 + (0.78 - pitch_ratio) * 1.2)

            peak = max(raw.values())
            raw["neutral"] = max(0.2, 1.0 - peak * 1.15)

        alpha = 0.12  # Smooth acoustic EMA
        for emo in EMOTIONS:
            self.fast_scores[emo] = alpha * raw[emo] + (1.0 - alpha) * self.fast_scores.get(emo, 0.0)

    def trigger_reflex(
        self,
        emotion: str,
        confidence: float,
        reason: str,
        hold_seconds: float = 2.6,
        meme_id: Optional[str] = None,
        meme_effect: str = "",
    ) -> None:
        if emotion not in EMOTIONS or not self.config.voice_reactive_fast_path:
            return
        now = time.monotonic()
        self.reflex_emotion = emotion
        self.reflex_meme = meme_id
        self.reflex_effect = meme_effect
        self.reflex_confidence = max(0.65, min(1.0, float(confidence)))
        self.reflex_reason = reason
        self.reflex_expires_at = now + max(1.2, min(4.5, float(hold_seconds)))
        self._last_switch_ts = now
        if (now - self._last_reflex_log_ts) >= 1.8:
            self._last_reflex_log_ts = now
            self.history.appendleft(
                UtteranceEvent(
                    timestamp=time.time(),
                    transcript=f"({emotion} vocal reflex)",
                    emotion=emotion,
                    meme_id=meme_id,
                    confidence=self.reflex_confidence,
                    source="reflex (<100ms)",
                    reason=reason,
                    prosody={"volume_level": "loud/shouting" if emotion == "angry" else "elevated"},
                )
            )
        self._recompute()

    def apply_smart_emotion(
        self,
        emotion: str,
        confidence: float,
        reason: str,
        transcript: str,
        source: str,
        prosody: Optional[Dict[str, Any]] = None,
        hold_seconds: Optional[float] = None,
        latency_ms: float = 0.0,
        ser_scores: Optional[Dict[str, float]] = None,
        meme_id: Optional[str] = None,
        meme_effect: str = "",
    ) -> None:
        if emotion not in EMOTIONS:
            return
        now = time.monotonic()
        if latency_ms > 0:
            self.last_latency_ms = round(latency_ms, 0)
        if ser_scores:
            self.last_ser_scores = ser_scores
        self.history.appendleft(
            UtteranceEvent(
                timestamp=time.time(),
                transcript=transcript,
                emotion=emotion,
                meme_id=meme_id,
                confidence=confidence,
                source=source,
                reason=reason,
                prosody=prosody or {},
            )
        )
        if emotion == "neutral" and not meme_id:
            if confidence >= 0.70 and now > (self.smart_expires_at - 1.5):
                self.smart_emotion = None
                self.smart_meme = None
                self.smart_effect = ""
                self._recompute()
            return

        if confidence >= 0.48 or meme_id:
            duration = hold_seconds if hold_seconds is not None else self.config.smart_hold_seconds
            target_hold = max(2.0, min(8.0, max(duration, self.config.smart_hold_seconds if not meme_id else duration)))
            self.smart_emotion = emotion
            self.smart_meme = meme_id
            self.smart_effect = meme_effect
            self.smart_confidence = confidence
            self.smart_reason = reason
            self.smart_source = source
            self.smart_expires_at = now + target_hold
            self.reflex_emotion = None
            self.reflex_meme = None
            self._last_switch_ts = now
            self._recompute()

    def set_manual_emotion(self, emotion: Optional[str]) -> None:
        self.manual_meme = None
        self.manual_effect = ""
        if emotion is None or emotion == "" or emotion == "auto":
            self.manual_emotion = None
        elif emotion in EMOTIONS:
            self.manual_emotion = emotion
        self._recompute()

    def set_manual_meme(self, meme_id: Optional[str], fallback_emotion: str = "neutral", effect: str = "pop") -> None:
        if not meme_id:
            self.manual_meme = None
            self.manual_effect = ""
        else:
            self.manual_emotion = fallback_emotion if fallback_emotion in EMOTIONS else "neutral"
            self.manual_meme = meme_id
            self.manual_effect = effect
        self._recompute()

    def summarize_recent_face(self) -> Dict[str, float]:
        if not self.config.camera_enabled or not self.recent_face_window:
            return {}
        keys = self.recent_face_window[0].keys()
        n = len(self.recent_face_window)
        return {k: round(sum(frame.get(k, 0.0) for frame in self.recent_face_window) / n, 3) for k in keys}

    def _recompute(self) -> None:
        now = time.monotonic()

        # 1. Manual override wins
        if self.manual_emotion or self.manual_meme:
            self.current_emotion = self.manual_emotion or "neutral"
            self.current_meme = self.manual_meme
            self.current_meme_effect = self.manual_effect
            self.current_source = "manual"
            self.current_confidence = 1.0
            self.current_reason = f"Manual meme ({self.manual_meme})" if self.manual_meme else "Manual override"
            return

        # 2. Tier 1 Instant Acoustic Reflex (<120ms screams / shouts / gasps / laughs)
        if self.reflex_emotion and now < self.reflex_expires_at:
            self.current_emotion = self.reflex_emotion
            self.current_meme = self.reflex_meme
            self.current_meme_effect = self.reflex_effect
            self.current_source = "reflex (<100ms)"
            self.current_confidence = self.reflex_confidence
            self.current_reason = self.reflex_reason
            return
        else:
            self.reflex_emotion = None
            self.reflex_meme = None
            self.reflex_effect = ""

        # 3. Tier 2 & 3 Active Smart Path (Meme Triggers + Wav2Vec2 SER + CUDA Whisper + Ollama)
        if (self.smart_emotion or self.smart_meme) and now < self.smart_expires_at:
            self.current_emotion = self.smart_emotion or "neutral"
            self.current_meme = self.smart_meme
            self.current_meme_effect = self.smart_effect
            self.current_source = self.smart_source or "ollama"
            self.current_confidence = self.smart_confidence
            self.current_reason = self.smart_reason
            return
        else:
            self.smart_emotion = None
            self.smart_meme = None
            self.smart_effect = ""

        self.current_meme = None
        self.current_meme_effect = ""

        # 3. Fast Path (Live Pitch+Volume if voice-only, or Facial if camera enabled)
        enter_thresh = 0.52 if not self.config.camera_enabled else float(self.config.face_threshold)
        exit_thresh = enter_thresh * 0.62
        margin = float(self.config.hysteresis_margin)
        dwell = float(self.config.min_dwell_seconds)
        confirm = float(self.config.confirm_seconds)

        non_neutral = {e: self.fast_scores.get(e, 0.0) for e in EMOTIONS if e != "neutral"}
        top_emotion = max(non_neutral, key=lambda e: non_neutral[e])
        top_score = non_neutral[top_emotion]

        cur = self.current_emotion
        cur_score = self.fast_scores.get(cur, 0.0)

        if cur == "neutral":
            desired = top_emotion if top_score >= enter_thresh else "neutral"
        else:
            if cur_score < exit_thresh:
                desired = top_emotion if top_score >= enter_thresh else "neutral"
            elif top_emotion != cur and top_score >= enter_thresh and top_score >= (cur_score + margin):
                desired = top_emotion
            else:
                desired = cur

        if desired == cur:
            self._pending_emotion = None
            self._pending_since = 0.0
        else:
            if self._pending_emotion != desired:
                self._pending_emotion = desired
                self._pending_since = now
            held_candidate = (now - self._pending_since) >= confirm
            dwell_elapsed = (now - self._last_switch_ts) >= dwell
            if held_candidate and dwell_elapsed:
                self.current_emotion = desired
                self._last_switch_ts = now
                self._pending_emotion = None
                self._pending_since = 0.0

        if self.config.camera_enabled:
            self.current_source = "face" if self.face_detected else "idle"
            self.current_reason = "Live facial tracking" if self.face_detected else "No face detected"
        else:
            self.current_source = "voice" if self.is_speaking else "idle"
            self.current_reason = (
                "Live pitch & volume tracking" if self.is_speaking else "Listening (voice-only mode)"
            )

        display_score = (
            self.fast_scores.get(self.current_emotion, 0.5)
            if self.current_emotion != "neutral"
            else max(0.5, self.fast_scores.get("neutral", 0.5))
        )
        self.current_confidence = round(float(display_score), 2)

    def overlay_payload(self) -> dict:
        self._recompute()
        return {
            "emotion": self.current_emotion,
            "meme": self.current_meme,
            "meme_effect": self.current_meme_effect,
            "is_speaking": self.is_speaking,
            "speaking_level": round(self.speaking_level, 3),
            "source": self.current_source,
            "confidence": round(self.current_confidence, 2),
        }

    def dashboard_payload(self, available_avatars: List[str]) -> dict:
        self._recompute()
        vol_ratio = round(self.audio_rms / max(0.015, self.baseline_rms), 2)
        pitch_ratio = (
            round(self.live_pitch_hz / max(75.0, self.baseline_pitch_hz), 2)
            if self.live_pitch_hz > 0
            else 0.0
        )
        return {
            "emotion": self.current_emotion,
            "meme": self.current_meme,
            "meme_effect": self.current_meme_effect,
            "meta": EMOTION_META.get(self.current_emotion, {}),
            "source": self.current_source,
            "confidence": round(self.current_confidence, 2),
            "reason": self.current_reason,
            "manual_emotion": self.manual_emotion,
            "manual_meme": self.manual_meme,
            "smart_remaining": round(max(0.0, self.smart_expires_at - time.monotonic()), 2)
            if self.smart_emotion
            else 0.0,
            "is_speaking": self.is_speaking,
            "speaking_level": round(self.speaking_level, 3),
            "audio_rms": round(self.audio_rms, 4),
            "voice_live": {
                "rms": round(self.audio_rms, 4),
                "recent_peak_rms": round(self.recent_peak_rms, 4),
                "baseline_rms": round(self.baseline_rms, 4),
                "volume_ratio": vol_ratio,
                "pitch_hz": round(self.live_pitch_hz, 1),
                "baseline_pitch_hz": round(self.baseline_pitch_hz, 1),
                "pitch_ratio": pitch_ratio,
                "pitch_variation": round(self.live_pitch_var, 3),
                "laugh_score": round(self.live_laugh_score, 3),
            },
            "face_detected": self.face_detected,
            "face_signals": {k: round(v, 3) for k, v in self.face_signals.items()},
            "fast_scores": {k: round(v, 3) for k, v in self.fast_scores.items()},
            "prosody": self.last_prosody,
            "ser_scores": self.last_ser_scores,
            "last_latency_ms": self.last_latency_ms,
            "status": {
                "camera": self.camera_status,
                "mic": self.mic_status,
                "whisper": self.whisper_status,
                "ser": self.ser_status,
                "ollama": self.ollama_status,
                "calibrating": self.calibrating,
            },
            "config": {
                "camera_enabled": self.config.camera_enabled,
                "mic_enabled": self.config.mic_enabled,
                "mic_device": self.config.mic_device,
                "smart_path_enabled": self.config.smart_path_enabled,
                "ser_enabled": self.config.ser_enabled,
                "voice_reactive_fast_path": self.config.voice_reactive_fast_path,
                "mic_threshold": round(self.config.mic_threshold, 4),
                "scream_threshold": round(self.config.scream_threshold, 3),
                "silence_tail_seconds": round(self.config.silence_tail_seconds, 2),
                "min_dwell_seconds": round(self.config.min_dwell_seconds, 2),
                "smart_hold_seconds": round(self.config.smart_hold_seconds, 2),
                "face_threshold": round(self.config.face_threshold, 2),
                "face_smoothing": round(self.config.face_smoothing, 2),
                "ollama_model": self.config.ollama_model,
                "whisper_model": self.config.whisper_model,
                "calibrated_emotions": sorted(self.config.emotion_prototypes.keys()),
            },
            "available_avatars": available_avatars,
            "history": [h.to_dict() for h in self.history],
        }
