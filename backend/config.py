from __future__ import annotations

import json
from dataclasses import dataclass, field, asdict
from pathlib import Path
from typing import Dict, List

ROOT_DIR = Path(__file__).resolve().parent.parent
ASSETS_RAW_DIR = ROOT_DIR / "assets" / "raw"
ASSETS_AVATARS_DIR = ROOT_DIR / "assets" / "avatars"
MODELS_DIR = ROOT_DIR / "models"
FRONTEND_DIR = ROOT_DIR / "frontend"
CALIBRATION_FILE = ROOT_DIR / "calibration.json"

EMOTIONS: List[str] = [
    "neutral",
    "happy",
    "laughing",
    "angry",
    "sad",
    "surprised",
    "sarcastic",
    "smug",
    "confused",
]

CORE_EMOTIONS = {"neutral", "happy", "laughing", "angry", "sad", "surprised"}
COMPLEX_EMOTIONS = {"sarcastic", "smug", "confused"}

EMOTION_META: Dict[str, Dict[str, str]] = {
    "neutral": {"label": "Neutral", "color": "#94a3b8", "hotkey": "1"},
    "happy": {"label": "Happy", "color": "#4ade80", "hotkey": "2"},
    "laughing": {"label": "Laughing", "color": "#facc15", "hotkey": "3"},
    "angry": {"label": "Angry", "color": "#f87171", "hotkey": "4"},
    "sad": {"label": "Sad", "color": "#60a5fa", "hotkey": "5"},
    "surprised": {"label": "Surprised", "color": "#c084fc", "hotkey": "6"},
    "sarcastic": {"label": "Sarcastic", "color": "#fb923c", "hotkey": "7"},
    "smug": {"label": "Smug", "color": "#e879f9", "hotkey": "8"},
    "confused": {"label": "Confused", "color": "#38bdf8", "hotkey": "9"},
}


@dataclass
class AppConfig:
    host: str = "127.0.0.1"
    port: int = 8765
    camera_index: int = 0
    camera_fps: int = 18
    camera_enabled: bool = False
    mic_enabled: bool = True
    mic_device: int | None = None
    mic_threshold: float = 0.010
    scream_threshold: float = 0.065
    silence_tail_seconds: float = 0.45
    whisper_model: str = "small"
    whisper_device: str = "auto"
    ollama_url: str = "http://127.0.0.1:11434"
    ollama_model: str = "qwen2.5:1.5b"
    smart_path_enabled: bool = True
    ser_enabled: bool = True
    min_dwell_seconds: float = 0.8
    face_threshold: float = 0.48
    face_smoothing: float = 0.14
    confirm_seconds: float = 0.35
    hysteresis_margin: float = 0.14
    smart_hold_seconds: float = 3.8
    voice_reactive_fast_path: bool = True
    neutral_baseline: Dict[str, float] = field(default_factory=dict)
    emotion_prototypes: Dict[str, Dict[str, float]] = field(default_factory=dict)

    def save_calibration(self) -> None:
        payload = {
            "mic_threshold": self.mic_threshold,
            "scream_threshold": self.scream_threshold,
            "silence_tail_seconds": self.silence_tail_seconds,
            "mic_device": self.mic_device,
            "camera_enabled": self.camera_enabled,
            "min_dwell_seconds": self.min_dwell_seconds,
            "smart_hold_seconds": self.smart_hold_seconds,
            "voice_reactive_fast_path": self.voice_reactive_fast_path,
            "ser_enabled": self.ser_enabled,
            "face_threshold": self.face_threshold,
            "face_smoothing": self.face_smoothing,
            "neutral_baseline": self.neutral_baseline,
            "emotion_prototypes": self.emotion_prototypes,
            "ollama_model": self.ollama_model,
            "whisper_model": self.whisper_model,
            "camera_index": self.camera_index,
        }
        CALIBRATION_FILE.write_text(json.dumps(payload, indent=2), encoding="utf-8")

    def load_calibration(self) -> None:
        if not CALIBRATION_FILE.exists():
            return
        try:
            data = json.loads(CALIBRATION_FILE.read_text(encoding="utf-8"))
            if "mic_threshold" in data:
                self.mic_threshold = float(data["mic_threshold"])
            if "scream_threshold" in data:
                self.scream_threshold = float(data["scream_threshold"])
            if "silence_tail_seconds" in data:
                self.silence_tail_seconds = float(data["silence_tail_seconds"])
            if "mic_device" in data:
                self.mic_device = data["mic_device"]
            if "camera_enabled" in data:
                self.camera_enabled = bool(data["camera_enabled"])
            if "min_dwell_seconds" in data:
                self.min_dwell_seconds = float(data["min_dwell_seconds"])
            if "smart_hold_seconds" in data:
                self.smart_hold_seconds = float(data["smart_hold_seconds"])
            if "voice_reactive_fast_path" in data:
                self.voice_reactive_fast_path = bool(data["voice_reactive_fast_path"])
            if "ser_enabled" in data:
                self.ser_enabled = bool(data["ser_enabled"])
            if "face_threshold" in data:
                self.face_threshold = float(data["face_threshold"])
            if "face_smoothing" in data:
                self.face_smoothing = float(data["face_smoothing"])
            if "neutral_baseline" in data and isinstance(data["neutral_baseline"], dict):
                self.neutral_baseline = {
                    str(k): float(v) for k, v in data["neutral_baseline"].items()
                }
            if "emotion_prototypes" in data and isinstance(data["emotion_prototypes"], dict):
                self.emotion_prototypes = {
                    str(emo): {str(k): float(v) for k, v in vec.items()}
                    for emo, vec in data["emotion_prototypes"].items()
                    if isinstance(vec, dict)
                }
            if "ollama_model" in data:
                self.ollama_model = str(data["ollama_model"])
            if "whisper_model" in data:
                self.whisper_model = str(data["whisper_model"])
            if "camera_index" in data:
                self.camera_index = int(data["camera_index"])
        except Exception:
            pass

    def to_public_dict(self) -> dict:
        return asdict(self)
