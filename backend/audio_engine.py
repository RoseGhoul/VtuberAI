from __future__ import annotations

import math
import threading
import time
from collections import deque
from typing import Any, Callable, Deque, Dict, List, Optional

import numpy as np
import sounddevice as sd
from scipy.signal import butter, filtfilt, resample_poly

from .config import AppConfig
from .state import EmotionStateMachine

TARGET_SAMPLE_RATE = 16000
_HP_B, _HP_A = butter(2, 85.0 / (TARGET_SAMPLE_RATE / 2.0), btype="highpass")


def list_input_devices() -> List[Dict[str, Any]]:
    devices: List[Dict[str, Any]] = []
    default_in = sd.default.device[0] if isinstance(sd.default.device, (list, tuple)) else sd.default.device
    for idx, dev in enumerate(sd.query_devices()):
        if dev["max_input_channels"] > 0:
            devices.append(
                {
                    "index": idx,
                    "name": str(dev["name"]).replace("\r", " ").replace("\n", " ").strip(),
                    "channels": int(dev["max_input_channels"]),
                    "samplerate": int(dev["default_samplerate"]),
                    "is_default": idx == default_in,
                }
            )
    return devices


def prepare_for_whisper(audio: np.ndarray, src_sr: int) -> np.ndarray:
    """
    Resample from native microphone sample rate (44.1/48 kHz) to 16 kHz,
    remove low-frequency laptop fan/desk rumble (<85 Hz), and normalize gain
    without over-amplifying silent room noise.
    """
    mono = audio.astype(np.float32)
    mono = mono - float(np.mean(mono))
    if src_sr != TARGET_SAMPLE_RATE and mono.size > 0:
        g = math.gcd(src_sr, TARGET_SAMPLE_RATE)
        mono = resample_poly(mono, TARGET_SAMPLE_RATE // g, src_sr // g).astype(np.float32)

    if mono.size > 64:
        try:
            mono = filtfilt(_HP_B, _HP_A, mono).astype(np.float32)
        except Exception:
            pass

    peak = float(np.max(np.abs(mono))) if mono.size else 0.0
    if peak > 0.008:
        # Gentle gain normalization (capped at 6x so faint background noise isn't blown up)
        gain = min(6.0, 0.78 / peak)
        mono = np.clip(mono * gain, -1.0, 1.0)
    return mono


def estimate_frame_pitch(frame: np.ndarray, sr: int) -> float:
    """Fast normalized autocorrelation pitch (F0) estimator in Hz (75–420 Hz). Returns 0 if unvoiced."""
    n = frame.size
    if n < 128:
        return 0.0
    x = frame.astype(np.float32) - float(np.mean(frame))
    energy = float(np.dot(x, x))
    if energy <= 1e-6:
        return 0.0
    min_lag = max(1, int(sr / 420))
    max_lag = min(n - 1, int(sr / 75))
    if max_lag <= min_lag:
        return 0.0
    corr = np.correlate(x, x, mode="full")[n - 1 :]
    window = corr[min_lag:max_lag]
    if window.size == 0:
        return 0.0
    best_idx = int(np.argmax(window))
    clarity = float(window[best_idx] / (corr[0] + 1e-8))
    if clarity < 0.38:
        return 0.0
    return float(sr / float(best_idx + min_lag))


def detect_laughter_envelope(
    env: np.ndarray,
    hop_s: float,
    pitch_var: float = 0.0,
    min_rms: float = 0.020,
    voiced_ratio: float = 1.0,
    mean_pitch_hz: float = 150.0,
) -> Dict[str, Any]:
    """
    Detects genuine voiced laughter (standalone or while speaking) using 3-9 Hz
    syllabic amplitude modulation + voiced human pitch confirmation.
    Strictly ignores inaudible sounds, breathing, keyboard clicks, and unvoiced noise!
    """
    # Hard gate: must have real audible vocal pitch (blocks breathing, clicks, faint noise!)
    if env.size < 12 or mean_pitch_hz < 90.0 or voiced_ratio < 0.25 or pitch_var < 0.11:
        return {"laugh_score": 0.0, "laugh_peaks": 0, "mod_depth": 0.0, "is_pulsing_laugh": False}

    active = env[env >= min_rms]
    if active.size < 8:
        return {"laugh_score": 0.0, "laugh_peaks": 0, "mod_depth": 0.0, "is_pulsing_laugh": False}

    mean_e = float(np.mean(active))
    if mean_e < min_rms * 1.15:
        return {"laugh_score": 0.0, "laugh_peaks": 0, "mod_depth": 0.0, "is_pulsing_laugh": False}

    # Include valleys between 'ha-ha-ha' pulses when computing modulation depth
    span = env[env >= min_rms * 0.35]
    mod_depth = float(np.std(span) / max(float(np.mean(span)), 1e-6)) if span.size >= 8 else 0.0

    kernel = np.array([0.25, 0.5, 0.25], dtype=np.float32)
    sm = np.convolve(env, kernel, mode="same")

    min_sep = max(2, int(0.095 / max(hop_s, 0.01)))
    peak_indices: List[int] = []
    thresh = max(min_rms * 1.35, mean_e * 0.85)

    for i in range(2, sm.size - 2):
        val = float(sm[i])
        if val < thresh:
            continue
        if val >= sm[i - 1] and val > sm[i + 1]:
            lo_left = float(np.min(sm[max(0, i - min_sep) : i]))
            lo_right = float(np.min(sm[i + 1 : min(sm.size, i + min_sep + 1)]))
            valley = min(lo_left, lo_right)
            prominence = val / max(valley, 1e-5)
            if prominence >= 1.35:
                if not peak_indices or (i - peak_indices[-1]) >= min_sep:
                    peak_indices.append(i)

    clustered = 0
    if len(peak_indices) >= 2:
        max_gap = int(0.34 / max(hop_s, 0.01))
        run = 1
        best_run = 1
        for a, b in zip(peak_indices, peak_indices[1:]):
            if (b - a) <= max_gap:
                run += 1
                best_run = max(best_run, run)
            else:
                run = 1
        clustered = best_run
    elif len(peak_indices) == 1:
        clustered = 1

    peak_part = min(1.0, max(0.0, (clustered - 2.0) / 3.0))
    mod_part = min(1.0, max(0.0, (mod_depth - 0.24) / 0.35))
    pitch_part = min(1.0, max(0.0, (pitch_var - 0.10) / 0.18))
    laugh_score = round(min(1.0, peak_part * 0.48 + mod_part * 0.30 + pitch_part * 0.22), 3)
    is_pulsing_laugh = clustered >= 4 and mod_depth >= 0.28 and pitch_var >= 0.12 and laugh_score >= 0.48

    return {
        "laugh_score": laugh_score,
        "laugh_peaks": int(clustered),
        "mod_depth": round(mod_depth, 3),
        "is_pulsing_laugh": bool(is_pulsing_laugh),
    }


def analyze_prosody(
    audio: np.ndarray,
    sr: int = TARGET_SAMPLE_RATE,
    baseline_pitch_hz: float = 0.0,
    baseline_rms: float = 0.035,
) -> Dict[str, Any]:
    """
    Rich local vocal prosody analyzer extracting:
    - Volume profile (RMS, peak, volume_level relative to speaker's normal voice)
    - Pitch profile (mean F0 Hz, pitch variance, pitch_level vs speaker baseline, rising/falling/monotone contour)
    - Speaking pace (syllabic energy peaks/sec: slow/drawn-out vs normal vs fast/excited)
    - Human-readable tone_tag for Ollama dialogue+prosody fusion
    """
    if audio.size < int(sr * 0.20):
        return {
            "duration_s": round(audio.size / sr, 2),
            "volume_level": "brief",
            "pitch_level": "unknown",
            "pitch_contour": "unknown",
            "speaking_pace": "normal",
            "tone_tag": "brief",
        }

    duration_s = audio.size / float(sr)
    rms = float(np.sqrt(np.mean(audio**2)) + 1e-8)
    peak = float(np.max(np.abs(audio)))

    # Frame-level F0 and energy envelope
    frame_len = int(sr * 0.04)  # 40ms
    hop = int(sr * 0.02)  # 20ms
    f0_values: List[float] = []
    env_values: List[float] = []

    for start in range(0, audio.size - frame_len, hop):
        frame = audio[start : start + frame_len]
        f_rms = float(np.sqrt(np.mean(frame**2)))
        env_values.append(f_rms)
        if f_rms >= max(rms * 0.32, 0.008):
            f0 = estimate_frame_pitch(frame, sr)
            if f0 > 0.0:
                f0_values.append(f0)

    # Pitch statistics & contour (first half vs second half)
    if len(f0_values) >= 4:
        f0_arr = np.array(f0_values, dtype=np.float32)
        mean_f0 = float(np.median(f0_arr))
        std_f0 = float(np.std(f0_arr))
        rel_var = std_f0 / max(mean_f0, 1.0)
        mid = len(f0_arr) // 2
        slope_ratio = (float(np.median(f0_arr[mid:])) - float(np.median(f0_arr[:mid]))) / max(mean_f0, 1.0)
    else:
        mean_f0 = 0.0
        std_f0 = 0.0
        rel_var = 0.0
        slope_ratio = 0.0

    # Relative pitch level vs speaker's running baseline
    ref_pitch = baseline_pitch_hz if baseline_pitch_hz > 60.0 else 150.0
    if mean_f0 <= 0.0:
        pitch_level = "unvoiced/whisper"
    elif mean_f0 >= ref_pitch * 1.24:
        pitch_level = "high/excited"
    elif mean_f0 <= ref_pitch * 0.84:
        pitch_level = "low/deep"
    else:
        pitch_level = "normal"

    # Pitch contour descriptor
    if rel_var > 0.20:
        pitch_contour = "animated/expressive"
    elif slope_ratio > 0.10:
        pitch_contour = "rising (question/surprise)"
    elif slope_ratio < -0.10:
        pitch_contour = "falling (deflated/statement)"
    elif 0.0 < rel_var < 0.095:
        pitch_contour = "monotone/flat (deadpan/sarcastic)"
    else:
        pitch_contour = "steady/conversational"

    # Relative volume level vs speaker's normal speaking RMS
    ref_rms = max(0.015, baseline_rms)
    vol_ratio = rms / ref_rms
    if peak > 0.48 or vol_ratio >= 2.1:
        volume_level = "loud/shouting"
    elif vol_ratio >= 1.35:
        volume_level = "elevated/energetic"
    elif vol_ratio <= 0.60:
        volume_level = "soft/quiet"
    else:
        volume_level = "normal"

    # Approximate speaking pace & acoustic laughter detection from syllabic envelope
    peaks = 0
    laugh_info = {"laugh_score": 0.0, "laugh_peaks": 0, "mod_depth": 0.0, "is_pulsing_laugh": False}
    if len(env_values) >= 5:
        env = np.array(env_values, dtype=np.float32)
        thresh = max(rms * 0.65, 0.01)
        for i in range(2, len(env) - 2):
            if env[i] > thresh and env[i] >= env[i - 1] and env[i] > env[i + 1]:
                peaks += 1
        voiced_ratio = len(f0_values) / max(1, len(env_values))
        laugh_info = detect_laughter_envelope(
            env,
            hop_s=0.02,
            pitch_var=rel_var,
            min_rms=max(0.018, rms * 0.40),
            voiced_ratio=voiced_ratio,
            mean_pitch_hz=mean_f0,
        )
    peaks_per_sec = peaks / max(duration_s, 0.3)
    if peaks_per_sec >= 5.2:
        speaking_pace = "fast/excited"
    elif peaks_per_sec <= 2.2:
        speaking_pace = "slow/drawn-out"
    else:
        speaking_pace = "normal"

    # Compact combined tone summary
    if laugh_info["is_pulsing_laugh"]:
        tone_tag = "laughing/chuckling"
    elif volume_level == "loud/shouting":
        tone_tag = "loud/intense"
    elif "monotone" in pitch_contour:
        tone_tag = "monotone/flat-deadpan"
    elif "animated" in pitch_contour or pitch_level == "high/excited":
        tone_tag = "animated/exaggerated-pitch"
    elif "rising" in pitch_contour:
        tone_tag = "rising/questioning"
    elif volume_level == "soft/quiet" or pitch_level == "low/deep":
        tone_tag = "soft/subdued"
    else:
        tone_tag = "conversational"

    return {
        "duration_s": round(duration_s, 2),
        "rms": round(rms, 4),
        "peak": round(peak, 3),
        "volume_level": volume_level,
        "mean_pitch_hz": round(mean_f0, 1),
        "baseline_pitch_hz": round(ref_pitch, 1),
        "pitch_level": pitch_level,
        "pitch_std_hz": round(std_f0, 1),
        "pitch_variation": round(rel_var, 3),
        "pitch_contour": pitch_contour,
        "speaking_pace": speaking_pace,
        "laugh_score": laugh_info["laugh_score"],
        "laugh_peaks": laugh_info["laugh_peaks"],
        "laughter_detected": laugh_info["is_pulsing_laugh"],
        "tone_tag": tone_tag,
    }


class LocalAudioEngine:
    """
    Voice-First Engine:
    1) Captures microphone at native Windows sample rate (44.1/48 kHz)
    2) Tracks live pitch (Hz), volume (RMS), and speaker baselines in real time
    3) Feeds smooth live acoustic signals (Fast Path) + complete utterances (Smart Path)
    """

    def __init__(
        self,
        config: AppConfig,
        state: EmotionStateMachine,
        on_utterance: Callable[[np.ndarray, Dict[str, Any], Dict[str, float]], None],
    ) -> None:
        self.config = config
        self.state = state
        self.on_utterance = on_utterance
        self._stop_event = threading.Event()
        self._thread: Optional[threading.Thread] = None
        self._reopen_requested: bool = False
        self._native_sr: int = TARGET_SAMPLE_RATE
        self._block_duration_s: float = 0.032

        self._pre_buffer: Deque[np.ndarray] = deque(maxlen=14)
        self._live_pitch_buf: Deque[np.ndarray] = deque(maxlen=3)  # ~96ms window for live pitch
        self._pitch_history: Deque[float] = deque(maxlen=180)      # speaker's running F0 baseline
        self._rms_history: Deque[float] = deque(maxlen=180)        # speaker's running RMS baseline
        self._recent_live_pitches: Deque[float] = deque(maxlen=18) # ~0.6s rolling pitch window

        self._speech_chunks: List[np.ndarray] = []
        self._in_speech: bool = False
        self._silence_frames: int = 0
        self._speech_frames: int = 0
        self._callback_counter: int = 0

        # Tier 1 instant reflex trackers (screams, shouts, laughter-while-speaking)
        self._loud_frames: int = 0
        self._last_reflex_ts: float = 0.0
        self._rms_envelope: Deque[float] = deque(maxlen=34)  # ~1.1s rolling envelope at 31 Hz
        self._live_laugh_score: float = 0.0

        self._calibrating_noise: bool = False
        self._noise_samples: List[float] = []
        self._noise_cal_until: float = 0.0

        self._calibrating_scream: bool = False
        self._scream_samples: List[float] = []
        self._scream_cal_until: float = 0.0

        self._recent_peak_rms: float = 0.0
        self._recent_peak_ts: float = 0.0

    def start(self) -> None:
        if self._thread and self._thread.is_alive():
            return
        self._stop_event.clear()
        self._thread = threading.Thread(target=self._run_loop, name="audio-engine", daemon=True)
        self._thread.start()

    def stop(self) -> None:
        self._stop_event.set()
        if self._thread and self._thread.is_alive():
            self._thread.join(timeout=2.0)

    def request_reopen(self) -> None:
        self._reopen_requested = True

    def start_noise_calibration(self, duration_seconds: float = 2.0) -> None:
        self._noise_samples = []
        self._noise_cal_until = time.monotonic() + duration_seconds
        self._calibrating_noise = True

    def start_scream_calibration(self, duration_seconds: float = 2.0) -> None:
        self._scream_samples = []
        self._scream_cal_until = time.monotonic() + duration_seconds
        self._calibrating_scream = True

    def _baseline_pitch(self) -> float:
        if len(self._pitch_history) < 8:
            return 150.0
        return float(np.median(np.array(self._pitch_history, dtype=np.float32)))

    def _baseline_rms(self) -> float:
        if len(self._rms_history) < 8:
            return max(0.035, self.config.mic_threshold * 3.0)
        return float(np.median(np.array(self._rms_history, dtype=np.float32)))

    def _run_loop(self) -> None:
        while not self._stop_event.is_set():
            if not self.config.mic_enabled:
                self.state.mic_status = "paused"
                self.state.update_audio(0.0, False)
                time.sleep(0.2)
                continue

            self._reopen_requested = False
            try:
                dev_idx = self.config.mic_device
                dev_info = sd.query_devices(dev_idx, "input")
                native_sr = int(dev_info["default_samplerate"]) or TARGET_SAMPLE_RATE
                block_size = max(256, int(native_sr * 0.032))
                self._native_sr = native_sr
                self._block_duration_s = block_size / float(native_sr)
                dev_name = str(dev_info["name"]).split("(")[0].strip()[:22]

                self.state.mic_status = f"active ({dev_name}, {native_sr // 1000}kHz)"
                with sd.InputStream(
                    samplerate=native_sr,
                    channels=1,
                    dtype="float32",
                    blocksize=block_size,
                    device=dev_idx,
                    callback=self._audio_callback,
                ):
                    while (
                        not self._stop_event.is_set()
                        and self.config.mic_enabled
                        and not self._reopen_requested
                    ):
                        time.sleep(0.1)
            except Exception as exc:
                self.state.mic_status = f"error ({exc.__class__.__name__})"
                self.state.update_audio(0.0, False)
                time.sleep(2.0)

    def _audio_callback(self, indata: np.ndarray, frames: int, time_info: Any, status: Any) -> None:
        chunk = indata[:, 0].copy()
        rms = float(np.sqrt(np.mean(chunk**2)))
        self._callback_counter += 1

        if self._calibrating_noise:
            self._noise_samples.append(rms)
            if time.monotonic() >= self._noise_cal_until and self._noise_samples:
                p90 = float(np.percentile(self._noise_samples, 90))
                self.config.mic_threshold = round(max(0.004, min(0.06, p90 * 2.2 + 0.002)), 4)
                self.config.save_calibration()
                self._calibrating_noise = False
                self._noise_samples = []

        if self._calibrating_scream:
            self._scream_samples.append(rms)
            if time.monotonic() >= self._scream_cal_until and self._scream_samples:
                # Set scream threshold at 72% of your recorded yell peak so yelling reliably triggers
                top_rms = float(np.percentile(self._scream_samples, 92))
                self.config.scream_threshold = round(
                    max(self.config.mic_threshold * 3.0, min(0.45, top_rms * 0.72)), 3
                )
                self.config.save_calibration()
                self._calibrating_scream = False
                self._scream_samples = []

        is_speaking = rms >= self.config.mic_threshold
        peak = float(np.max(np.abs(chunk)))
        self._live_pitch_buf.append(chunk)

        now = time.monotonic()
        if rms > self._recent_peak_rms or (now - self._recent_peak_ts) > 2.5:
            self._recent_peak_rms = rms
            self._recent_peak_ts = now

        live_pitch = 0.0
        if is_speaking:
            # Only learn normal-voice baseline RMS when NOT screaming/shouting!
            if rms < self.config.scream_threshold * 0.70:
                self._rms_history.append(rms)
            if self._callback_counter % 2 == 0 and len(self._live_pitch_buf) >= 2:
                win = np.concatenate(list(self._live_pitch_buf), axis=0)
                live_pitch = estimate_frame_pitch(win, self._native_sr)
                if live_pitch > 0.0:
                    if rms < self.config.scream_threshold * 0.80:
                        self._pitch_history.append(live_pitch)
                    self._recent_live_pitches.append(live_pitch)
        else:
            if len(self._recent_live_pitches) > 0 and self._callback_counter % 4 == 0:
                self._recent_live_pitches.popleft()

        base_pitch = self._baseline_pitch()
        base_rms = self._baseline_rms()
        pitch_var = 0.0
        cur_pitch = 0.0
        if len(self._recent_live_pitches) >= 3:
            p_arr = np.array(self._recent_live_pitches, dtype=np.float32)
            cur_pitch = float(np.median(p_arr))
            pitch_var = float(np.std(p_arr) / max(cur_pitch, 1.0))

        # --- TIER 1 INSTANT ACOUSTIC REFLEXES (<120ms, zero Whisper wait!) ---
        self._rms_envelope.append(rms)
        env_arr = np.array(self._rms_envelope, dtype=np.float32)
        voiced_ratio = len(self._recent_live_pitches) / 14.0
        laugh_min_rms = max(self.config.mic_threshold * 3.0, 0.020)
        laugh_live = detect_laughter_envelope(
            env_arr,
            hop_s=self._block_duration_s,
            pitch_var=pitch_var,
            min_rms=laugh_min_rms,
            voiced_ratio=voiced_ratio,
            mean_pitch_hz=cur_pitch,
        )
        self._live_laugh_score = float(laugh_live["laugh_score"])

        # Adaptive scream trigger: respects user's scream_threshold (never drops below 85% of it)
        adaptive_scream = max(
            self.config.scream_threshold * 0.85,
            min(self.config.scream_threshold, base_rms * 2.8),
        )
        is_loud_scream = (rms >= adaptive_scream) or (peak >= 0.34 and rms >= adaptive_scream * 0.78)
        if is_loud_scream:
            self._loud_frames += 1
        else:
            self._loud_frames = max(0, self._loud_frames - 1)

        if self.config.voice_reactive_fast_path:
            # 1) Laughing (requires real audible voiced speech + rhythmic ha-ha-ha pulses!)
            can_laugh = (now - self._last_reflex_ts) >= 0.65 or self.state.reflex_emotion != "laughing"
            if laugh_live["is_pulsing_laugh"] and is_speaking and rms >= laugh_min_rms and can_laugh:
                self.state.trigger_reflex(
                    "laughing",
                    confidence=max(0.78, min(0.95, 0.55 + self._live_laugh_score * 0.45)),
                    reason=f"Instant laughter pulse ({laugh_live['laugh_peaks']} bursts, mod {laugh_live['mod_depth']:.2f})",
                    hold_seconds=2.8,
                )
                self._loud_frames = 0
                self._last_reflex_ts = now
            # 2) Scream / Loud Rage (~96ms of sustained loud audio, NOT a pulsing laugh!)
            elif self._loud_frames >= 3 and (now - self._last_reflex_ts) >= 0.45:
                recent_env = env_arr[-18:] if env_arr.size >= 18 else env_arr
                recent_laugh = detect_laughter_envelope(
                    recent_env,
                    hop_s=self._block_duration_s,
                    pitch_var=pitch_var,
                    min_rms=laugh_min_rms,
                    voiced_ratio=voiced_ratio,
                    mean_pitch_hz=cur_pitch,
                )
                if recent_laugh["laugh_peaks"] >= 4 and recent_laugh["mod_depth"] >= 0.32:
                    self.state.trigger_reflex(
                        "laughing",
                        confidence=0.88,
                        reason=f"Loud bursting laugh ({recent_laugh['laugh_peaks']} pulses, mod {recent_laugh['mod_depth']:.2f})",
                        hold_seconds=2.8,
                    )
                    self._loud_frames = 0
                    self._last_reflex_ts = now
                else:
                    zcr = float(np.mean(np.abs(np.diff(np.signbit(chunk).astype(np.int8)))))
                    pitch_ratio = (cur_pitch / max(75.0, base_pitch)) if cur_pitch > 0 else 1.0
                    if self._loud_frames == 3 and pitch_ratio > 1.45 and zcr < 0.12 and peak < 0.38:
                        self.state.trigger_reflex(
                            "surprised",
                            confidence=0.88,
                            reason=f"Instant shout/gasp spike (RMS {rms:.3f}, pitch {int(cur_pitch)}Hz)",
                            hold_seconds=2.4,
                        )
                    else:
                        self.state.trigger_reflex(
                            "angry",
                            confidence=0.94,
                            reason=f"Instant scream/rage reflex (RMS {rms:.3f} >= {adaptive_scream:.3f}, peak {peak:.2f})",
                            hold_seconds=3.2,
                            meme_id="why_rage",
                            meme_effect="shake",
                        )
                    self._last_reflex_ts = now

        self.state.update_audio(
            rms=rms,
            is_speaking=is_speaking,
            live_pitch_hz=cur_pitch,
            baseline_pitch_hz=base_pitch,
            live_pitch_var=pitch_var,
            baseline_rms=base_rms,
            recent_peak_rms=self._recent_peak_rms,
            live_laugh_score=self._live_laugh_score,
        )

        if not self.config.smart_path_enabled:
            self._speech_chunks.clear()
            self._in_speech = False
            return

        if is_speaking:
            if not self._in_speech:
                self._in_speech = True
                self._speech_chunks = list(self._pre_buffer)
                self._speech_frames = 0
            self._speech_chunks.append(chunk)
            self._speech_frames += 1
            self._silence_frames = 0
        else:
            self._pre_buffer.append(chunk)
            if self._in_speech:
                self._speech_chunks.append(chunk)
                self._silence_frames += 1

        max_frames = int(6.5 / self._block_duration_s)
        silence_sec = max(0.25, min(1.2, float(self.config.silence_tail_seconds)))
        silence_limit = int(silence_sec / self._block_duration_s)
        min_speech_frames = int(0.22 / self._block_duration_s)

        if self._in_speech and (
            self._silence_frames >= silence_limit or self._speech_frames >= max_frames
        ):
            chunks = self._speech_chunks
            spoke_enough = self._speech_frames >= min_speech_frames
            self._speech_chunks = []
            self._in_speech = False
            self._silence_frames = 0
            self._speech_frames = 0

            if spoke_enough and chunks:
                raw_audio = np.concatenate(chunks, axis=0)
                prosody = analyze_prosody(
                    raw_audio,
                    sr=self._native_sr,
                    baseline_pitch_hz=base_pitch,
                    baseline_rms=base_rms,
                )
                audio_16k = prepare_for_whisper(raw_audio, src_sr=self._native_sr)
                self.state.update_audio(
                    rms=rms,
                    is_speaking=False,
                    prosody=prosody,
                    live_pitch_hz=cur_pitch,
                    baseline_pitch_hz=base_pitch,
                    live_pitch_var=pitch_var,
                    baseline_rms=base_rms,
                )
                self.on_utterance(audio_16k, prosody, {})
