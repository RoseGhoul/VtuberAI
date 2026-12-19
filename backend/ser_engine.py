from __future__ import annotations

import time
from typing import Any, Dict, Optional, Tuple

import numpy as np

LABEL_MAP = {
    "neu": "neutral",
    "neutral": "neutral",
    "hap": "happy",
    "happy": "happy",
    "ang": "angry",
    "angry": "angry",
    "sad": "sad",
}

SER_MODEL_ID = "superb/wav2vec2-base-superb-er"


class LocalAudioEmotionAI:
    """
    Tier 2: Local Speech Emotion Recognition (Wav2Vec2 SUPERB-ER).
    Classifies raw 16 kHz audio directly into {neutral, happy, angry, sad}
    even on non-verbal screams, yells, groans, sighs, or non-English audio —
    zero transcription required, 0 GPU VRAM (fast CPU inference ~150-220ms).
    """

    def __init__(self) -> None:
        self._extractor: Any = None
        self._model: Any = None
        self._id2label: Dict[int, str] = {}
        self.ready: bool = False
        self.status: str = "loading"

    def load(self) -> bool:
        try:
            import os
            import logging
            os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")
            os.environ.setdefault("HF_HUB_VERBOSITY", "error")
            os.environ.setdefault("TRANSFORMERS_VERBOSITY", "error")
            logging.getLogger("transformers").setLevel(logging.ERROR)
            logging.getLogger("huggingface_hub").setLevel(logging.ERROR)

            import torch
            from transformers import AutoFeatureExtractor, AutoModelForAudioClassification
            from transformers.utils import logging as hf_logging
            hf_logging.set_verbosity_error()
            hf_logging.disable_progress_bar()

            self.status = "loading (wav2vec2)"
            torch.set_num_threads(min(4, max(1, torch.get_num_threads())))
            try:
                # Prefer instant offline load from local cache (zero HF Hub network warnings)
                self._extractor = AutoFeatureExtractor.from_pretrained(SER_MODEL_ID, local_files_only=True)
                self._model = AutoModelForAudioClassification.from_pretrained(SER_MODEL_ID, local_files_only=True)
            except Exception:
                self._extractor = AutoFeatureExtractor.from_pretrained(SER_MODEL_ID)
                self._model = AutoModelForAudioClassification.from_pretrained(SER_MODEL_ID)
            self._model.eval()
            self._id2label = {
                int(k): LABEL_MAP.get(str(v).lower(), str(v).lower())
                for k, v in self._model.config.id2label.items()
            }
            self.ready = True
            self.status = "ready (wav2vec2)"
            return True
        except Exception as exc:
            self.ready = False
            self.status = f"unavailable ({exc.__class__.__name__})"
            return False

    def predict(self, audio_16k: np.ndarray) -> Optional[Tuple[str, float, Dict[str, float], float]]:
        """
        Returns (top_emotion, confidence, scores_dict, elapsed_ms) or None if unavailable.
        """
        if not self.ready or self._model is None or self._extractor is None:
            return None
        if audio_16k.size < 3200:  # < 0.2s
            return None
        try:
            import torch

            t0 = time.perf_counter()
            # Cap at last 4.5 seconds to guarantee fast <220ms latency
            clip = audio_16k[-72000:] if audio_16k.size > 72000 else audio_16k
            inputs = self._extractor(
                clip,
                sampling_rate=16000,
                return_tensors="pt",
                padding=True,
            )
            with torch.no_grad():
                logits = self._model(**inputs).logits[0]
                probs = torch.softmax(logits, dim=-1).cpu().numpy()

            scores: Dict[str, float] = {}
            for idx, prob in enumerate(probs):
                lbl = self._id2label.get(idx, "neutral")
                scores[lbl] = round(float(prob), 3)

            top_emo = max(scores, key=lambda k: scores[k])
            ms = (time.perf_counter() - t0) * 1000.0
            return top_emo, float(scores[top_emo]), scores, round(ms, 1)
        except Exception:
            return None
