from __future__ import annotations

import json
import os
import queue
import re
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any, Dict, Optional, Tuple

import httpx
import numpy as np

from .config import EMOTIONS, AppConfig
from .memes import MemeCatalog
from .ser_engine import LocalAudioEmotionAI
from .state import EmotionStateMachine

COMPACT_SYSTEM_PROMPT = """Ultra-fast streamer emotion & meme router.
Inputs: dialogue, voice (volume/pitch/contour/laugh), optional Audio-AI (neutral/happy/angry/sad).
Valid emotions (e): neutral,happy,laughing,angry,sad,surprised,sarcastic,smug,confused.
Optional meme id (m) ONLY if dialogue strongly fits one of these memes (else null):
{meme_table}

Rules:
- Positive words + monotone/flat pitch or angry/sad Audio-AI -> e="sarcastic", m="sure_buddy" (or "this_is_fine" if about chaos).
- Speaking while laughing (laughter_detected=true) -> e="laughing", m="cry_laugh" if hilarious else null.
- Plain normal commentary -> e="neutral", m=null.

Return ONLY ultra-compact JSON (NO extra text, NO reason field):
{{"e":"<emotion>","m":null,"c":0.85}}"""


def _register_windows_cuda_dlls() -> None:
    if sys.platform != "win32":
        return
    site_packages = Path(sys.executable).resolve().parent.parent / "Lib" / "site-packages" / "nvidia"
    if not site_packages.exists():
        return
    for sub in ("cublas", "cudnn", "cuda_runtime"):
        bin_dir = site_packages / sub / "bin"
        if bin_dir.exists():
            try:
                os.add_dll_directory(str(bin_dir))
            except Exception:
                pass
            if str(bin_dir) not in os.environ.get("PATH", ""):
                os.environ["PATH"] = str(bin_dir) + os.pathsep + os.environ.get("PATH", "")


class LocalSmartEmotionEngine:
    """
    Ultra-Fast 3-Tier Realtime Pipeline (~0.35-0.55s end-to-end):
    - Parallel CUDA Whisper (base.en ~85ms) + Wav2Vec2 SER (~180ms)
    - 0 ms Fast-Bypass for all 22 Meme Triggers + strong acoustic reactions (skips Ollama!)
    - 18-token compact Ollama JSON (~160-220ms) for sarcasm & correlated meme paraphrases
    """

    def __init__(self, config: AppConfig, state: EmotionStateMachine, memes: MemeCatalog) -> None:
        self.config = config
        self.state = state
        self.memes = memes
        self._queue: "queue.Queue[Tuple[np.ndarray, Dict[str, Any], Dict[str, float]]]" = queue.Queue(maxsize=4)
        self._stop_event = threading.Event()
        self._thread: Optional[threading.Thread] = None
        self._pool = ThreadPoolExecutor(max_workers=2, thread_name_prefix="audio-ai")
        self._whisper_model: Any = None
        self._ser = LocalAudioEmotionAI()
        self._ollama_available: bool = False
        self._last_ollama_check: float = 0.0

    def start(self) -> None:
        if self._thread and self._thread.is_alive():
            return
        self._stop_event.clear()
        self._thread = threading.Thread(target=self._worker_loop, name="smart-emotion", daemon=True)
        self._thread.start()

    def stop(self) -> None:
        self._stop_event.set()
        if self._thread and self._thread.is_alive():
            self._thread.join(timeout=2.0)

    def submit_utterance(
        self, audio: np.ndarray, prosody: Dict[str, Any], face_summary: Dict[str, float]
    ) -> None:
        try:
            self._queue.put_nowait((audio, prosody, face_summary))
        except queue.Full:
            try:
                self._queue.get_nowait()
                self._queue.put_nowait((audio, prosody, face_summary))
            except Exception:
                pass

    def test_text_utterance(
        self,
        transcript: str,
        tone_tag: str = "monotone/flat-deadpan",
        face_summary: Optional[Dict[str, float]] = None,
        volume_level: Optional[str] = None,
        pitch_level: Optional[str] = None,
        pitch_contour: Optional[str] = None,
        speaking_pace: Optional[str] = None,
    ) -> Dict[str, Any]:
        t0 = time.perf_counter()
        prosody = {
            "tone_tag": tone_tag,
            "volume_level": volume_level or ("loud/shouting" if "loud" in tone_tag else "soft/quiet" if "soft" in tone_tag else "normal"),
            "pitch_level": pitch_level or ("high/excited" if "animated" in tone_tag else "low/deep" if "soft" in tone_tag else "normal"),
            "pitch_contour": pitch_contour or ("monotone/flat (deadpan/sarcastic)" if "monotone" in tone_tag else "animated/expressive" if "animated" in tone_tag else "rising (question/surprise)" if "rising" in tone_tag else "steady/conversational"),
            "speaking_pace": speaking_pace or ("slow/drawn-out" if "monotone" in tone_tag else "normal"),
            "duration_s": 1.8,
            "pitch_variation": 0.05 if "monotone" in tone_tag else 0.24 if "animated" in tone_tag else 0.14,
            "laughter_detected": False,
            "laugh_score": 0.0,
        }
        emo, meme_id, effect, conf, hold, reason, source = self._classify_dialogue_and_memes(
            transcript, prosody, {}
        )
        ms = (time.perf_counter() - t0) * 1000.0
        self.state.apply_smart_emotion(
            emotion=emo,
            confidence=conf,
            reason=reason,
            transcript=transcript,
            source=source,
            prosody=prosody,
            hold_seconds=hold,
            latency_ms=ms,
            meme_id=meme_id,
            meme_effect=effect,
        )
        return {
            "transcript": transcript,
            "emotion": emo,
            "meme": meme_id,
            "meme_effect": effect,
            "confidence": conf,
            "hold_seconds": hold,
            "reason": reason,
            "source": source,
            "latency_ms": round(ms, 1),
            "prosody": prosody,
        }

    def _check_ollama(self, force: bool = False) -> bool:
        now = time.monotonic()
        if not force and (now - self._last_ollama_check) < 20.0:
            return self._ollama_available
        self._last_ollama_check = now
        try:
            resp = httpx.get(f"{self.config.ollama_url}/api/tags", timeout=1.5)
            if resp.status_code == 200:
                models = [m.get("name", "") for m in resp.json().get("models", [])]
                if any(self.config.ollama_model == m or m.startswith(self.config.ollama_model) for m in models):
                    self._ollama_available = True
                    self.state.ollama_status = f"ready ({self.config.ollama_model})"
                    return True
                elif models:
                    preferred = next((m for m in models if "1.5b" in m), models[0])
                    self.config.ollama_model = preferred
                    self._ollama_available = True
                    self.state.ollama_status = f"ready ({preferred})"
                    return True
                else:
                    self._ollama_available = False
                    self.state.ollama_status = "no_models_pulled"
                    return False
        except Exception:
            pass
        self._ollama_available = False
        self.state.ollama_status = "offline (fast fallback)"
        return False

    def _warmup_ollama(self) -> None:
        if not self._ollama_available:
            return
        try:
            self.state.ollama_status = f"warming ({self.config.ollama_model})"
            httpx.post(
                f"{self.config.ollama_url}/api/chat",
                json={
                    "model": self.config.ollama_model,
                    "stream": False,
                    "keep_alive": "30m",
                    "options": {"num_predict": 1},
                    "messages": [{"role": "user", "content": "ok"}],
                },
                timeout=60.0,
            )
            self.state.ollama_status = f"ready ({self.config.ollama_model})"
        except Exception:
            pass

    def _load_whisper(self) -> None:
        _register_windows_cuda_dlls()
        from faster_whisper import WhisperModel

        try:
            self.state.whisper_status = f"loading CUDA ({self.config.whisper_model})"
            model = WhisperModel(
                self.config.whisper_model,
                device="cuda",
                compute_type="int8_float16",
            )
            list(model.transcribe(np.zeros(3200, dtype=np.float32), language="en", beam_size=1)[0])
            self._whisper_model = model
            self.state.whisper_status = f"ready CUDA ({self.config.whisper_model})"
            return
        except Exception:
            pass

        try:
            self.state.whisper_status = f"loading CPU ({self.config.whisper_model})"
            self._whisper_model = WhisperModel(self.config.whisper_model, device="cpu", compute_type="int8")
            self.state.whisper_status = f"ready CPU ({self.config.whisper_model})"
        except Exception as exc:
            self._whisper_model = None
            self.state.whisper_status = f"error: {exc.__class__.__name__}"

    def _load_ser(self) -> None:
        if not self.config.ser_enabled:
            self.state.ser_status = "disabled"
            return
        self.state.ser_status = "loading (wav2vec2)"
        self._ser.load()
        self.state.ser_status = self._ser.status

    def _worker_loop(self) -> None:
        self._check_ollama(force=True)
        f_w = self._pool.submit(self._load_whisper)
        f_s = self._pool.submit(self._load_ser)
        self._warmup_ollama()
        f_w.result()
        f_s.result()

        while not self._stop_event.is_set():
            try:
                audio, prosody, _ = self._queue.get(timeout=0.35)
            except queue.Empty:
                self._check_ollama(force=False)
                continue

            if not self.config.smart_path_enabled:
                continue

            t0 = time.perf_counter()

            # Run CUDA Whisper (base.en ~85ms) AND Wav2Vec2 SER (~180ms) IN PARALLEL!
            f_stt = self._pool.submit(self._transcribe, audio)
            f_ser = (
                self._pool.submit(self._ser.predict, audio)
                if (self.config.ser_enabled and self._ser.ready)
                else None
            )

            transcript = f_stt.result()
            ser_out = f_ser.result() if f_ser is not None else None
            ser_scores: Dict[str, float] = ser_out[2] if ser_out else {}

            # CASE A: Non-verbal sound (scream, laugh, grunt, sigh, sharp "HUH?!")
            if not transcript or len(transcript.strip()) < 2:
                nonverbal = self._classify_nonverbal(prosody, ser_out)
                if nonverbal is not None:
                    emo, meme_id, effect, conf, hold, reason = nonverbal
                    ms = (time.perf_counter() - t0) * 1000.0
                    self.state.apply_smart_emotion(
                        emotion=emo,
                        confidence=conf,
                        reason=reason,
                        transcript="(non-verbal vocal reaction)",
                        source="wav2vec2+audio",
                        prosody=prosody,
                        hold_seconds=hold,
                        latency_ms=ms,
                        ser_scores=ser_scores,
                        meme_id=meme_id,
                        meme_effect=effect,
                    )
                continue

            # CASE B: Dialogue -> 0ms Meme Fast-Bypass OR Ultra-Compact 20-token Ollama!
            emo, meme_id, effect, conf, hold, reason, source = self._classify_dialogue_and_memes(
                transcript, prosody, ser_scores
            )
            ms = (time.perf_counter() - t0) * 1000.0
            self.state.apply_smart_emotion(
                emotion=emo,
                confidence=conf,
                reason=reason,
                transcript=transcript,
                source=source,
                prosody=prosody,
                hold_seconds=hold,
                latency_ms=ms,
                ser_scores=ser_scores,
                meme_id=meme_id,
                meme_effect=effect,
            )

    def _classify_nonverbal(
        self,
        prosody: Dict[str, Any],
        ser_out: Optional[Tuple[str, float, Dict[str, float], float]],
    ) -> Optional[Tuple[str, Optional[str], str, float, float, str]]:
        vol = str(prosody.get("volume_level", "normal"))
        pitch = str(prosody.get("pitch_level", "normal"))
        contour = str(prosody.get("pitch_contour", "steady"))
        peak = float(prosody.get("peak", 0.0))
        rms = float(prosody.get("rms", 0.0))
        mean_f0 = float(prosody.get("mean_pitch_hz", 0.0))
        dur = float(prosody.get("duration_s", 1.0))
        laugh_detected = bool(prosody.get("laughter_detected", False))
        laugh_score = float(prosody.get("laugh_score", 0.0))

        # Strict silence/inaudible gate: NEVER trigger memes/laughter on faint breathing or clicks!
        audible_floor = max(self.config.mic_threshold * 2.8, 0.018)
        if rms < audible_floor and peak < 0.12:
            return None

        # 0) Clear voiced non-verbal laughter (requires real voiced pitch + audible RMS!)
        if mean_f0 >= 90.0 and rms >= audible_floor and (
            laugh_detected or (laugh_score >= 0.55 and ser_out and ser_out[0] == "happy" and ser_out[1] >= 0.62)
        ):
            return "laughing", None, "bounce", max(0.84, laugh_score), 3.0, f"Voiced non-verbal laughter (score {laugh_score:.2f})"

        # 1) Short sharp rising "HUH?!" grunt -> Fisheye Meme!
        if dur <= 0.65 and mean_f0 >= 110.0 and rms >= audible_floor and "rising" in contour and pitch == "high/excited":
            return "confused", "huh_fisheye", "fisheye", 0.80, 2.8, "Sharp rising 'HUH?!' vocal sound"

        # 2) Loud scream / rage -> WHY?! Rage meme!
        if vol == "loud/shouting" or peak >= 0.36 or rms >= self.config.scream_threshold:
            if laugh_detected and ser_out and ser_out[0] == "happy" and ser_out[1] >= 0.65:
                return "laughing", "cry_laugh", "bounce", float(ser_out[1]), 3.0, "Loud vocal laughter"
            return "angry", "why_rage", "shake", 0.90, 3.2, f"Non-verbal scream / rage ({vol})"

        # 3) Wav2Vec2 SER subtler vocal cues (only when clearly voiced & high confidence)
        if ser_out and mean_f0 >= 90.0 and rms >= audible_floor:
            top_emo, conf, _, _ = ser_out
            if top_emo == "angry" and conf >= 0.60:
                return "angry", None, "", conf, 3.0, f"Audio AI angry vocalization ({int(conf*100)}%)"
            if top_emo == "happy" and conf >= 0.78 and laugh_score >= 0.35:
                return "laughing", None, "bounce", conf, 2.8, f"Audio AI laughter ({int(conf*100)}%)"
            if top_emo == "sad" and conf >= 0.65:
                return "sad", None, "", conf, 3.0, f"Audio AI sigh/sadness ({int(conf*100)}%)"
        return None

    def _transcribe(self, audio: np.ndarray) -> str:
        if self._whisper_model is None:
            return ""
        try:
            segments, _ = self._whisper_model.transcribe(
                audio,
                language="en",
                beam_size=1,
                temperature=0.0,
                max_new_tokens=36,
                vad_filter=False,
                no_speech_threshold=0.60,
                log_prob_threshold=-0.85,
                compression_ratio_threshold=2.2,
                condition_on_previous_text=False,
                initial_prompt="Natural spoken English gaming commentary.",
            )
            text = " ".join(seg.text.strip() for seg in segments).strip()
            cleaned = text.lower().strip(" .!?,")
            if cleaned in {"", "you", "thank you", "thanks for watching", "bye", "subtitles by", "okay", "um", "uh"}:
                return ""
            return text
        except Exception:
            return ""

    def _classify_dialogue_and_memes(
        self,
        transcript: str,
        prosody: Dict[str, Any],
        ser_scores: Dict[str, float],
    ) -> Tuple[str, Optional[str], str, float, float, str, str]:
        """
        Ultra-fast 3-stage routing:
        1) 0 ms Direct/Alias Meme Matcher -> skips Ollama completely!
        2) 0 ms Strong Acoustic Bypass (clear speaking-while-laughing or shouting without irony)
        3) Compact 20-token Ollama qwen2.5:1.5b (~170ms) for sarcasm & correlated meme paraphrases
        """
        # Stage 1: Instant 0 ms meme trigger check
        meme_hit = self.memes.match_fast(transcript, prosody)
        if meme_hit is not None:
            spec, matched = meme_hit
            return (
                spec.emotion,
                spec.id,
                spec.effect,
                0.94,
                spec.hold_seconds,
                f'Meme trigger "{matched}" -> {spec.label}',
                "meme-fast (0ms)",
            )

        # Stage 2: 0 ms bypass for obvious laughing-while-speaking
        if bool(prosody.get("laughter_detected", False)) and ser_scores.get("angry", 0.0) < 0.55:
            return (
                "laughing",
                None,
                "bounce",
                max(0.82, float(prosody.get("laugh_score", 0.8))),
                3.2,
                "Speaking while laughing (0ms acoustic bypass)",
                "audio-fast (0ms)",
            )

        # Stage 3: Ultra-compact Ollama (20 tokens ~170ms) for sarcasm & correlated memes
        if self._check_ollama():
            llm_res = self._query_ollama_compact(transcript, prosody, ser_scores)
            if llm_res is not None:
                emo, meme_id, conf = llm_res
                spec = self.memes.get(meme_id) if meme_id else None
                if spec is not None:
                    return (
                        spec.emotion if emo == "neutral" else emo,
                        spec.id,
                        spec.effect,
                        conf,
                        spec.hold_seconds,
                        f"Correlated meme -> {spec.label}",
                        "ollama+meme",
                    )
                return (
                    emo,
                    None,
                    "",
                    conf,
                    self.config.smart_hold_seconds,
                    f"Ollama voice+dialogue ({prosody.get('tone_tag', 'voice')})",
                    "ollama+ser" if ser_scores else "ollama",
                )

        # Stage 4: Fast local fallback
        emo, conf, hold, reason = self._heuristic_fallback(transcript, prosody, ser_scores)
        return emo, None, "", conf, hold, reason, "heuristic"

    def _query_ollama_compact(
        self,
        transcript: str,
        prosody: Dict[str, Any],
        ser_scores: Dict[str, float],
    ) -> Optional[Tuple[str, Optional[str], float]]:
        system_prompt = COMPACT_SYSTEM_PROMPT.format(meme_table=self.memes.compact_ollama_list())
        voice = {
            "vol": prosody.get("volume_level", "normal"),
            "pitch": prosody.get("pitch_level", "normal"),
            "contour": prosody.get("pitch_contour", "steady"),
            "laugh": bool(prosody.get("laughter_detected", False)),
        }
        user_msg = f'"{transcript}"\nV:{json.dumps(voice, separators=(",", ":"))}'
        if ser_scores:
            user_msg += f'\nAI:{json.dumps(ser_scores, separators=(",", ":"))}'
        try:
            resp = httpx.post(
                f"{self.config.ollama_url}/api/chat",
                json={
                    "model": self.config.ollama_model,
                    "stream": False,
                    "format": "json",
                    "keep_alive": "30m",
                    "options": {"temperature": 0.1, "num_predict": 28},
                    "messages": [
                        {"role": "system", "content": system_prompt},
                        {"role": "user", "content": user_msg},
                    ],
                },
                timeout=8.0,
            )
            if resp.status_code != 200:
                return None
            content = resp.json().get("message", {}).get("content", "")
            data = json.loads(content)
            emo = str(data.get("e") or data.get("emotion") or "neutral").lower().strip()
            if emo not in EMOTIONS:
                emo = "neutral"
            raw_m = data.get("m") or data.get("meme")
            meme_id = str(raw_m).lower().strip() if raw_m and str(raw_m).lower() != "null" else None
            if meme_id and self.memes.get(meme_id) is None:
                meme_id = None
            conf = float(data.get("c") or data.get("confidence") or 0.78)
            return emo, meme_id, max(0.0, min(1.0, conf))
        except Exception:
            self._ollama_available = False
            self.state.ollama_status = "offline (fast fallback)"
            return None

    def _heuristic_fallback(
        self,
        transcript: str,
        prosody: Dict[str, Any],
        ser_scores: Dict[str, float],
    ) -> Tuple[str, float, float, str]:
        t = transcript.lower().strip()
        vol = str(prosody.get("volume_level", "normal"))
        pitch = str(prosody.get("pitch_level", "normal"))
        contour = str(prosody.get("pitch_contour", "steady"))
        is_monotone = "monotone" in contour
        ser_ang = ser_scores.get("angry", 0.0)
        ser_hap = ser_scores.get("happy", 0.0)
        ser_sad = ser_scores.get("sad", 0.0)

        if (is_monotone or ser_ang > 0.4) and re.search(r"\b(great|awesome|wonderful|love|fair|genius|nice)\b", t):
            return "sarcastic", 0.82, 3.5, "Sarcastic tone mismatch"
        if "loud/shouting" in vol or ser_ang >= 0.55:
            return "angry", max(0.76, ser_ang), 3.2, f"Loud/angry voice ({vol})"
        if ser_sad >= 0.58 or ("soft" in vol and "falling" in contour):
            return "sad", max(0.74, ser_sad), 3.2, f"Subdued voice ({vol}, {pitch})"
        if ser_hap >= 0.62 and not is_monotone:
            return "happy", ser_hap, 3.0, "Upbeat voice"
        return "neutral", 0.65, 2.0, "Calm speech"
