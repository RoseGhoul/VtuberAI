from __future__ import annotations

import math
import os
import threading
import time
from typing import Dict, List, Optional, Tuple

# Prevent MSMF hardware-transform read errors on certain Windows UVC cameras
os.environ.setdefault("OPENCV_VIDEOIO_MSMF_ENABLE_HW_TRANSFORMS", "0")

import cv2
import mediapipe as mp
from mediapipe.tasks import python as mp_python
from mediapipe.tasks.python import vision as mp_vision

from .config import EMOTIONS, MODELS_DIR, AppConfig
from .state import EmotionStateMachine

MODEL_PATH = MODELS_DIR / "face_landmarker.task"

KEY_BLENDSHAPES = [
    "mouthSmileLeft",
    "mouthSmileRight",
    "mouthFrownLeft",
    "mouthFrownRight",
    "jawOpen",
    "browDownLeft",
    "browDownRight",
    "browInnerUp",
    "browOuterUpLeft",
    "browOuterUpRight",
    "eyeWideLeft",
    "eyeWideRight",
    "eyeSquintLeft",
    "eyeSquintRight",
    "eyeLookOutLeft",
    "eyeLookInLeft",
    "eyeLookOutRight",
    "eyeLookInRight",
    "mouthPucker",
    "mouthPressLeft",
    "mouthPressRight",
    "cheekSquintLeft",
    "cheekSquintRight",
    "noseSneerLeft",
    "noseSneerRight",
]


class PrivateFaceTracker:
    """
    Captures webcam frames 100% locally in memory (NEVER exposed to OBS /overlay)
    and extracts 52 ARKit-style facial blendshapes via MediaPipe FaceLandmarker.
    Supports personal few-shot prototype calibration for each emotion.
    """

    def __init__(self, config: AppConfig, state: EmotionStateMachine) -> None:
        self.config = config
        self.state = state
        self._stop_event = threading.Event()
        self._thread: Optional[threading.Thread] = None
        self._calibration_samples: List[Dict[str, float]] = []
        self._calibration_target: str = "neutral"
        self._calibrate_until: float = 0.0
        self._lock = threading.Lock()
        self._preview_jpeg: Optional[bytes] = None
        self._reopen_requested: bool = False

    def start(self) -> None:
        if self._thread and self._thread.is_alive():
            return
        self._stop_event.clear()
        self._thread = threading.Thread(target=self._run_loop, name="face-tracker", daemon=True)
        self._thread.start()

    def stop(self) -> None:
        self._stop_event.set()
        if self._thread and self._thread.is_alive():
            self._thread.join(timeout=2.0)

    def request_reopen(self) -> None:
        self._reopen_requested = True

    def start_calibration(self, emotion: str = "neutral", duration_seconds: float = 3.0) -> None:
        with self._lock:
            self._calibration_samples = []
            self._calibration_target = emotion if emotion in EMOTIONS else "neutral"
            self._calibrate_until = time.monotonic() + duration_seconds
            self.state.calibrating = True

    def get_private_preview_jpeg(self) -> Optional[bytes]:
        with self._lock:
            return self._preview_jpeg

    def _create_landmarker(self) -> Optional[mp_vision.FaceLandmarker]:
        if not MODEL_PATH.exists():
            self.state.camera_status = "missing_model"
            return None
        base_options = mp_python.BaseOptions(model_asset_path=str(MODEL_PATH))
        options = mp_vision.FaceLandmarkerOptions(
            base_options=base_options,
            running_mode=mp_vision.RunningMode.VIDEO,
            output_face_blendshapes=True,
            output_facial_transformation_matrixes=False,
            num_faces=1,
            min_face_detection_confidence=0.45,
            min_face_presence_confidence=0.45,
            min_tracking_confidence=0.45,
        )
        return mp_vision.FaceLandmarker.create_from_options(options)

    def _open_working_camera(self) -> Tuple[Optional[cv2.VideoCapture], str]:
        """
        Try both MSMF and DirectShow backends across configured index (and fallback 0..2),
        verifying that a real frame can actually be read (detects Lenovo E-Shutter / privacy locks).
        """
        indices = [self.config.camera_index] + [i for i in range(3) if i != self.config.camera_index]
        opened_but_blocked = False

        for idx in indices:
            for backend in (cv2.CAP_MSMF, cv2.CAP_DSHOW, cv2.CAP_ANY):
                cap = cv2.VideoCapture(idx, backend)
                if not cap.isOpened():
                    cap.release()
                    continue
                cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
                cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
                cap.set(cv2.CAP_PROP_FPS, self.config.camera_fps)

                got_frame = False
                for _ in range(5):
                    ok, frame = cap.read()
                    if ok and frame is not None and frame.size > 0:
                        got_frame = True
                        break
                    time.sleep(0.05)

                if got_frame:
                    self.config.camera_index = idx
                    return cap, f"active (cam {idx})"

                opened_but_blocked = True
                cap.release()

        if opened_but_blocked:
            return None, "blocked / E-shutter OFF (check side camera switch)"
        return None, "unavailable (no camera found)"

    def _run_loop(self) -> None:
        landmarker = self._create_landmarker()
        if landmarker is None:
            return

        cap: Optional[cv2.VideoCapture] = None
        last_ts_ms = 0
        consecutive_read_fails = 0
        last_preview_ts = 0.0

        try:
            while not self._stop_event.is_set():
                if not self.config.camera_enabled:
                    if cap is not None:
                        cap.release()
                        cap = None
                    with self._lock:
                        self._preview_jpeg = None
                    self.state.camera_status = "paused"
                    self.state.update_face(False, {"neutral": 1.0}, {})
                    time.sleep(0.2)
                    continue

                if self._reopen_requested and cap is not None:
                    cap.release()
                    cap = None
                    self._reopen_requested = False

                if cap is None or not cap.isOpened():
                    self.state.camera_status = "connecting..."
                    cap, status_msg = self._open_working_camera()
                    self.state.camera_status = status_msg
                    if cap is None:
                        with self._lock:
                            self._preview_jpeg = None
                        self.state.update_face(False, {"neutral": 1.0}, {})
                        time.sleep(2.5)
                        continue
                    consecutive_read_fails = 0

                loop_start = time.monotonic()
                ok, frame = cap.read()
                if not ok or frame is None:
                    consecutive_read_fails += 1
                    if consecutive_read_fails >= 8:
                        self.state.camera_status = "blocked / E-shutter OFF"
                        cap.release()
                        cap = None
                        time.sleep(1.5)
                    continue
                consecutive_read_fails = 0

                # Flip horizontally for natural mirror preview
                frame = cv2.flip(frame, 1)
                rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
                ts_ms = int(time.monotonic() * 1000)
                if ts_ms <= last_ts_ms:
                    ts_ms = last_ts_ms + 1
                last_ts_ms = ts_ms

                result = landmarker.detect_for_video(mp_image, ts_ms)
                detected = bool(result.face_blendshapes)

                if detected:
                    raw_bs = {
                        cat.category_name: float(cat.score)
                        for cat in result.face_blendshapes[0]
                    }
                    self._handle_calibration(raw_bs)
                    adj_bs = self._apply_baseline(raw_bs)
                    scores, signals = self._score_emotions(adj_bs)
                    self.state.update_face(True, scores, signals)
                else:
                    self.state.update_face(False, {"neutral": 1.0}, {})

                # Update private local-only preview thumbnail (~6 fps) for dashboard diagnostics
                now = time.monotonic()
                if now - last_preview_ts >= 0.16:
                    last_preview_ts = now
                    preview = cv2.resize(frame, (320, 240))
                    if detected and result.face_landmarks:
                        h, w = preview.shape[:2]
                        xs = [int(lm.x * w) for lm in result.face_landmarks[0]]
                        ys = [int(lm.y * h) for lm in result.face_landmarks[0]]
                        cv2.rectangle(
                            preview,
                            (max(0, min(xs) - 8), max(0, min(ys) - 8)),
                            (min(w - 1, max(xs) + 8), min(h - 1, max(ys) + 8)),
                            (74, 222, 128),
                            2,
                        )
                        cv2.putText(
                            preview,
                            f"FACE OK: {self.state.current_emotion.upper()}",
                            (8, 22),
                            cv2.FONT_HERSHEY_SIMPLEX,
                            0.55,
                            (74, 222, 128),
                            2,
                        )
                    else:
                        cv2.putText(
                            preview,
                            "NO FACE DETECTED",
                            (8, 22),
                            cv2.FONT_HERSHEY_SIMPLEX,
                            0.55,
                            (96, 165, 250),
                            2,
                        )
                    enc_ok, buf = cv2.imencode(".jpg", preview, [cv2.IMWRITE_JPEG_QUALITY, 72])
                    if enc_ok:
                        with self._lock:
                            self._preview_jpeg = buf.tobytes()

                frame_budget = 1.0 / max(5, self.config.camera_fps)
                elapsed = time.monotonic() - loop_start
                if elapsed < frame_budget:
                    time.sleep(frame_budget - elapsed)
        finally:
            if cap is not None:
                cap.release()
            landmarker.close()

    def _handle_calibration(self, raw_bs: Dict[str, float]) -> None:
        with self._lock:
            if not self.state.calibrating:
                return
            sample = {k: raw_bs.get(k, 0.0) for k in KEY_BLENDSHAPES}
            self._calibration_samples.append(sample)
            if time.monotonic() >= self._calibrate_until and self._calibration_samples:
                n = len(self._calibration_samples)
                avg_vec = {
                    k: round(sum(s[k] for s in self._calibration_samples) / n, 4)
                    for k in KEY_BLENDSHAPES
                }
                if self._calibration_target == "neutral":
                    self.config.neutral_baseline = avg_vec
                else:
                    # Store delta from neutral baseline as personal prototype for this emotion
                    base = self.config.neutral_baseline
                    delta_vec = {
                        k: round(max(0.0, avg_vec[k] - base.get(k, 0.0) * 0.75), 4)
                        for k in KEY_BLENDSHAPES
                    }
                    self.config.emotion_prototypes[self._calibration_target] = delta_vec
                self.config.save_calibration()
                self.state.calibrating = False
                self._calibration_samples = []

    def _apply_baseline(self, raw_bs: Dict[str, float]) -> Dict[str, float]:
        if not self.config.neutral_baseline:
            return raw_bs
        adjusted: Dict[str, float] = {}
        for k, v in raw_bs.items():
            base = self.config.neutral_baseline.get(k, 0.0)
            adjusted[k] = max(0.0, min(1.0, v - base))
        return adjusted

    def _prototype_similarity(self, bs: Dict[str, float], proto: Dict[str, float]) -> float:
        dot = sum(bs.get(k, 0.0) * proto.get(k, 0.0) for k in KEY_BLENDSHAPES)
        n1 = math.sqrt(sum(bs.get(k, 0.0) ** 2 for k in KEY_BLENDSHAPES))
        n2 = math.sqrt(sum(proto.get(k, 0.0) ** 2 for k in KEY_BLENDSHAPES))
        if n1 < 0.08 or n2 < 0.08:
            return 0.0
        cos = dot / (n1 * n2)
        mag_ratio = min(1.0, n1 / max(n2 * 0.75, 0.1))
        return max(0.0, min(1.0, cos * mag_ratio))

    @staticmethod
    def _dz(val: float, floor: float) -> float:
        """Deadzone that suppresses webcam micro-jitter below `floor`."""
        if val <= floor:
            return 0.0
        return min(1.0, (val - floor) / max(1e-5, 1.0 - floor))

    def _score_emotions(self, bs: Dict[str, float]) -> tuple[Dict[str, float], Dict[str, float]]:
        smile_l = bs.get("mouthSmileLeft", 0.0)
        smile_r = bs.get("mouthSmileRight", 0.0)
        smile = self._dz(0.5 * (smile_l + smile_r), 0.12)
        smile_asym = self._dz(abs(smile_l - smile_r), 0.16)

        frown = self._dz(0.5 * (bs.get("mouthFrownLeft", 0.0) + bs.get("mouthFrownRight", 0.0)), 0.14)
        raw_jaw = bs.get("jawOpen", 0.0)
        # While talking, normal speech opens the jaw & moves lips — damp speech-induced jaw triggers
        speaking_damp = 0.40 if self.state.is_speaking else 1.0
        jaw_open = self._dz(raw_jaw, 0.14) * speaking_damp

        brow_down = self._dz(0.5 * (bs.get("browDownLeft", 0.0) + bs.get("browDownRight", 0.0)), 0.14)
        brow_inner_up = self._dz(bs.get("browInnerUp", 0.0), 0.14)
        brow_outer_l = bs.get("browOuterUpLeft", 0.0)
        brow_outer_r = bs.get("browOuterUpRight", 0.0)
        brow_outer_up = self._dz(0.5 * (brow_outer_l + brow_outer_r), 0.14)
        brow_asym = self._dz(abs(brow_outer_l - brow_outer_r), 0.18)

        eye_wide = self._dz(0.5 * (bs.get("eyeWideLeft", 0.0) + bs.get("eyeWideRight", 0.0)), 0.14)
        eye_squint = self._dz(0.5 * (bs.get("eyeSquintLeft", 0.0) + bs.get("eyeSquintRight", 0.0)), 0.15)
        cheek_squint = self._dz(0.5 * (bs.get("cheekSquintLeft", 0.0) + bs.get("cheekSquintRight", 0.0)), 0.14)
        nose_sneer = self._dz(0.5 * (bs.get("noseSneerLeft", 0.0) + bs.get("noseSneerRight", 0.0)), 0.14)
        mouth_pucker = self._dz(bs.get("mouthPucker", 0.0), 0.18) * speaking_damp
        mouth_press = self._dz(0.5 * (bs.get("mouthPressLeft", 0.0) + bs.get("mouthPressRight", 0.0)), 0.16) * speaking_damp

        side_eye = self._dz(
            max(
                bs.get("eyeLookOutLeft", 0.0) * bs.get("eyeLookInRight", 0.0),
                bs.get("eyeLookInLeft", 0.0) * bs.get("eyeLookOutRight", 0.0),
            )
            ** 0.5,
            0.22,
        )

        # Balanced natural expression curves (deliberate expressions win; micro-twitches stay neutral)
        laughing = min(
            1.0,
            (smile * 0.55 + cheek_squint * 0.45 + raw_jaw * 0.45)
            if (smile > 0.30 and cheek_squint > 0.18 and raw_jaw > 0.24)
            else 0.0,
        )
        happy = min(1.0, smile * 0.90 + cheek_squint * 0.28 - jaw_open * 0.15)
        angry = min(
            1.0,
            brow_down * 0.85 + nose_sneer * 0.40 + mouth_press * 0.25 + frown * 0.25 - smile * 0.55,
        )
        sad = min(1.0, brow_inner_up * 0.65 + frown * 0.80 - smile * 0.65 - brow_down * 0.25)
        surprised = min(
            1.0,
            eye_wide * 0.78 + brow_outer_up * 0.58 + brow_inner_up * 0.25 + jaw_open * 0.32 - brow_down * 0.45,
        )
        smug = min(
            1.0,
            smile_asym * 0.95 + eye_squint * 0.32 + (0.12 if (0.18 < smile < 0.55 and raw_jaw < 0.12) else 0.0) - frown * 0.45,
        )
        sarcastic = min(
            1.0,
            brow_asym * 0.88 + side_eye * 0.50 + smile_asym * 0.45 - jaw_open * 0.35,
        )
        confused = min(
            1.0,
            brow_asym * 0.75 + brow_inner_up * 0.42 + mouth_pucker * 0.38 + brow_down * 0.20 - smile * 0.55,
        )

        scores: Dict[str, float] = {e: 0.0 for e in EMOTIONS}
        scores["laughing"] = max(0.0, laughing)
        scores["happy"] = max(0.0, happy)
        scores["angry"] = max(0.0, angry)
        scores["sad"] = max(0.0, sad)
        scores["surprised"] = max(0.0, surprised)
        scores["smug"] = max(0.0, smug)
        scores["sarcastic"] = max(0.0, sarcastic)
        scores["confused"] = max(0.0, confused)

        # Blend personal few-shot prototypes if the user has calibrated specific expressions
        for emo, proto in self.config.emotion_prototypes.items():
            if emo in scores and emo != "neutral":
                sim = self._prototype_similarity(bs, proto)
                scores[emo] = max(scores[emo], sim * 0.95)

        peak_non_neutral = max(scores.values())
        scores["neutral"] = max(0.12, 1.0 - peak_non_neutral * 1.25)

        signals = {
            "smile": round(smile, 3),
            "smirk_asym": round(smile_asym, 3),
            "frown": round(frown, 3),
            "jaw_open": round(jaw_open, 3),
            "brow_down": round(brow_down, 3),
            "brow_up": round(max(brow_inner_up, brow_outer_up), 3),
            "brow_asym": round(brow_asym, 3),
            "eye_wide": round(eye_wide, 3),
            "eye_squint": round(eye_squint, 3),
            "side_eye": round(side_eye, 3),
        }
        return scores, signals
