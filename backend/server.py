from __future__ import annotations

import asyncio
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any, Dict, List, Optional, Set

from fastapi import FastAPI, HTTPException, Response, WebSocket, WebSocketDisconnect
from fastapi.responses import FileResponse, HTMLResponse
from pydantic import BaseModel

from .audio_engine import LocalAudioEngine, list_input_devices
from .config import ASSETS_AVATARS_DIR, EMOTIONS, EMOTION_META, FRONTEND_DIR, AppConfig
from .face_tracker import PrivateFaceTracker
from .memes import ASSETS_MEMES_DIR, MemeCatalog
from .state import EmotionStateMachine
from .stt_sarcasm import LocalSmartEmotionEngine

config = AppConfig()
config.load_calibration()
memes = MemeCatalog()
state = EmotionStateMachine(config)
smart_engine = LocalSmartEmotionEngine(config, state, memes)
face_tracker = PrivateFaceTracker(config, state)
audio_engine = LocalAudioEngine(config, state, on_utterance=smart_engine.submit_utterance)

overlay_clients: Set[WebSocket] = set()
dashboard_clients: Set[WebSocket] = set()


def get_available_avatars() -> List[str]:
    found: List[str] = []
    for emotion in EMOTIONS:
        if (ASSETS_AVATARS_DIR / f"{emotion}.png").exists():
            found.append(emotion)
    return found


async def _broadcast_loop() -> None:
    while True:
        try:
            if overlay_clients:
                payload = state.overlay_payload()
                dead = []
                for ws in list(overlay_clients):
                    try:
                        await ws.send_json(payload)
                    except Exception:
                        dead.append(ws)
                for ws in dead:
                    overlay_clients.discard(ws)

            if dashboard_clients:
                payload = state.dashboard_payload(get_available_avatars())
                dead = []
                for ws in list(dashboard_clients):
                    try:
                        await ws.send_json(payload)
                    except Exception:
                        dead.append(ws)
                for ws in dead:
                    dashboard_clients.discard(ws)
        except Exception:
            pass
        await asyncio.sleep(0.05)  # 20 Hz smooth updates


@asynccontextmanager
async def lifespan(app: FastAPI):
    smart_engine.start()
    if config.camera_enabled:
        face_tracker.start()
    else:
        state.camera_status = "disabled (voice mode)"
    audio_engine.start()
    task = asyncio.create_task(_broadcast_loop())
    try:
        yield
    finally:
        task.cancel()
        audio_engine.stop()
        face_tracker.stop()
        smart_engine.stop()


app = FastAPI(title="Sai Local VTuber Engine", lifespan=lifespan)


class ManualEmotionRequest(BaseModel):
    emotion: Optional[str] = None


class ManualMemeRequest(BaseModel):
    meme_id: Optional[str] = None


class SettingsUpdateRequest(BaseModel):
    camera_enabled: Optional[bool] = None
    camera_index: Optional[int] = None
    mic_enabled: Optional[bool] = None
    mic_device: Optional[int] = None
    smart_path_enabled: Optional[bool] = None
    ser_enabled: Optional[bool] = None
    voice_reactive_fast_path: Optional[bool] = None
    mic_threshold: Optional[float] = None
    scream_threshold: Optional[float] = None
    silence_tail_seconds: Optional[float] = None
    min_dwell_seconds: Optional[float] = None
    smart_hold_seconds: Optional[float] = None
    face_threshold: Optional[float] = None
    face_smoothing: Optional[float] = None
    ollama_model: Optional[str] = None


class CalibrateRequest(BaseModel):
    emotion: str = "neutral"


class TestUtteranceRequest(BaseModel):
    transcript: str
    tone_tag: str = "monotone/flat-deadpan"
    volume_level: Optional[str] = None
    pitch_level: Optional[str] = None
    pitch_contour: Optional[str] = None
    speaking_pace: Optional[str] = None
    face_summary: Optional[Dict[str, float]] = None


NO_CACHE_HEADERS = {"Cache-Control": "no-store, no-cache, must-revalidate"}


@app.get("/", response_class=HTMLResponse)
async def root_dashboard() -> FileResponse:
    return FileResponse(FRONTEND_DIR / "dashboard.html", headers=NO_CACHE_HEADERS)


@app.get("/dashboard", response_class=HTMLResponse)
async def dashboard_page() -> FileResponse:
    return FileResponse(FRONTEND_DIR / "dashboard.html", headers=NO_CACHE_HEADERS)


@app.get("/overlay", response_class=HTMLResponse)
async def overlay_page() -> FileResponse:
    return FileResponse(FRONTEND_DIR / "overlay.html", headers=NO_CACHE_HEADERS)


@app.get("/favicon.ico")
async def favicon() -> Response:
    icon = ASSETS_AVATARS_DIR / "neutral.png"
    if icon.exists():
        return FileResponse(icon, media_type="image/png", headers=NO_CACHE_HEADERS)
    return Response(status_code=204)


FALLBACK_SPRITES = {
    "smug": "sarcastic",
    "confused": "neutral",
}


@app.get("/avatars/{emotion}.png")
async def serve_avatar(emotion: str) -> FileResponse:
    if emotion not in EMOTIONS:
        raise HTTPException(status_code=404, detail="Unknown emotion")
    target = ASSETS_AVATARS_DIR / f"{emotion}.png"
    if not target.exists() and emotion in FALLBACK_SPRITES:
        target = ASSETS_AVATARS_DIR / f"{FALLBACK_SPRITES[emotion]}.png"
    if not target.exists():
        target = ASSETS_AVATARS_DIR / "neutral.png"
    if not target.exists():
        raise HTTPException(status_code=404, detail="Avatar image not found")
    return FileResponse(target, media_type="image/png", headers=NO_CACHE_HEADERS)


@app.get("/memes/{meme_id}.png")
async def serve_meme(meme_id: str) -> FileResponse:
    spec = memes.get(meme_id)
    if spec is None:
        raise HTTPException(status_code=404, detail="Unknown meme")
    target = ASSETS_MEMES_DIR / f"{spec.id}.png"
    if target.exists():
        return FileResponse(target, media_type="image/png", headers=NO_CACHE_HEADERS)
    # Graceful fallback to best matching base emotion sprite until custom meme PNG is generated
    fb = ASSETS_AVATARS_DIR / f"{spec.emotion}.png"
    if not fb.exists() and spec.emotion in FALLBACK_SPRITES:
        fb = ASSETS_AVATARS_DIR / f"{FALLBACK_SPRITES[spec.emotion]}.png"
    if not fb.exists():
        fb = ASSETS_AVATARS_DIR / "neutral.png"
    return FileResponse(fb, media_type="image/png", headers=NO_CACHE_HEADERS)


@app.get("/api/memes")
async def list_memes() -> Dict[str, Any]:
    memes.reload()
    return {"memes": memes.list_dicts()}


@app.post("/api/meme")
async def set_manual_meme(req: ManualMemeRequest) -> Dict[str, Any]:
    if not req.meme_id or req.meme_id == "auto":
        state.set_manual_emotion(None)
        return {"ok": True, "meme": None}
    spec = memes.get(req.meme_id)
    if spec is None:
        raise HTTPException(status_code=404, detail="Unknown meme")
    state.set_manual_meme(spec.id, fallback_emotion=spec.emotion, effect=spec.effect)
    return {"ok": True, "meme": spec.id, "effect": spec.effect}


@app.get("/api/meta")
async def get_meta() -> Dict[str, Any]:
    return {
        "emotions": EMOTIONS,
        "meta": EMOTION_META,
        "available_avatars": get_available_avatars(),
        "overlay_url": f"http://{config.host}:{config.port}/overlay",
    }


@app.get("/api/state")
async def get_state() -> Dict[str, Any]:
    return state.dashboard_payload(get_available_avatars())


@app.post("/api/emotion")
async def set_emotion(req: ManualEmotionRequest) -> Dict[str, Any]:
    state.set_manual_emotion(req.emotion)
    return {"ok": True, "manual_emotion": state.manual_emotion, "current": state.current_emotion}


@app.get("/api/audio_devices")
async def get_audio_devices() -> Dict[str, Any]:
    return {"devices": list_input_devices(), "selected": config.mic_device}


@app.get("/api/camera_preview.jpg")
async def camera_preview() -> Response:
    """Private local-only diagnostic thumbnail for /dashboard (never loaded by /overlay)."""
    jpg = face_tracker.get_private_preview_jpeg()
    if not jpg:
        raise HTTPException(status_code=404, detail="No camera frame available")
    return Response(content=jpg, media_type="image/jpeg", headers={"Cache-Control": "no-store"})


@app.post("/api/settings")
async def update_settings(req: SettingsUpdateRequest) -> Dict[str, Any]:
    if req.camera_enabled is not None:
        config.camera_enabled = req.camera_enabled
        config.save_calibration()
        if config.camera_enabled:
            face_tracker.start()
        else:
            face_tracker.stop()
            state.camera_status = "disabled (voice mode)"
    if req.camera_index is not None:
        config.camera_index = int(req.camera_index)
        config.save_calibration()
        face_tracker.request_reopen()
    if req.mic_enabled is not None:
        config.mic_enabled = req.mic_enabled
    if req.mic_device is not None:
        config.mic_device = None if req.mic_device < 0 else int(req.mic_device)
        config.save_calibration()
        audio_engine.request_reopen()
    if req.smart_path_enabled is not None:
        config.smart_path_enabled = req.smart_path_enabled
    if req.ser_enabled is not None:
        config.ser_enabled = bool(req.ser_enabled)
        config.save_calibration()
    if req.voice_reactive_fast_path is not None:
        config.voice_reactive_fast_path = bool(req.voice_reactive_fast_path)
        config.save_calibration()
    if req.mic_threshold is not None:
        config.mic_threshold = max(0.002, min(0.25, float(req.mic_threshold)))
        config.save_calibration()
    if req.scream_threshold is not None:
        config.scream_threshold = max(0.015, min(0.50, float(req.scream_threshold)))
        config.save_calibration()
    if req.silence_tail_seconds is not None:
        config.silence_tail_seconds = max(0.25, min(1.20, float(req.silence_tail_seconds)))
        config.save_calibration()
    if req.min_dwell_seconds is not None:
        config.min_dwell_seconds = max(0.3, min(3.5, float(req.min_dwell_seconds)))
        config.save_calibration()
    if req.smart_hold_seconds is not None:
        config.smart_hold_seconds = max(1.5, min(8.0, float(req.smart_hold_seconds)))
        config.save_calibration()
    if req.face_threshold is not None:
        config.face_threshold = max(0.20, min(0.80, float(req.face_threshold)))
        config.save_calibration()
    if req.face_smoothing is not None:
        config.face_smoothing = max(0.05, min(0.45, float(req.face_smoothing)))
        config.save_calibration()
    if req.ollama_model is not None and req.ollama_model.strip():
        config.ollama_model = req.ollama_model.strip()
        config.save_calibration()
        smart_engine._check_ollama(force=True)
    return {"ok": True, "config": config.to_public_dict()}


@app.post("/api/calibrate")
async def calibrate_expression(req: Optional[CalibrateRequest] = None) -> Dict[str, Any]:
    emotion = req.emotion if req else "neutral"
    face_tracker.start_calibration(emotion=emotion, duration_seconds=3.0)
    if emotion == "neutral":
        audio_engine.start_noise_calibration(duration_seconds=2.0)
    return {"ok": True, "emotion": emotion, "message": f"Hold your '{emotion}' expression for 3 seconds..."}


@app.post("/api/calibrate_mic")
async def calibrate_mic_noise() -> Dict[str, Any]:
    audio_engine.start_noise_calibration(duration_seconds=2.0)
    return {"ok": True, "message": "Stay quiet for 2 seconds to measure ambient noise floor..."}


@app.post("/api/calibrate_scream")
async def calibrate_mic_scream() -> Dict[str, Any]:
    audio_engine.start_scream_calibration(duration_seconds=2.0)
    return {"ok": True, "message": "Shout or scream for 2 seconds to set your exact scream trigger!"}


@app.post("/api/calibrate/reset")
async def reset_calibration() -> Dict[str, Any]:
    config.neutral_baseline = {}
    config.emotion_prototypes = {}
    config.save_calibration()
    return {"ok": True}


@app.post("/api/test_utterance")
async def test_utterance(req: TestUtteranceRequest) -> Dict[str, Any]:
    loop = asyncio.get_running_loop()
    result = await loop.run_in_executor(
        None,
        smart_engine.test_text_utterance,
        req.transcript,
        req.tone_tag,
        req.face_summary,
        req.volume_level,
        req.pitch_level,
        req.pitch_contour,
        req.speaking_pace,
    )
    return result


@app.websocket("/ws/overlay")
async def ws_overlay(ws: WebSocket) -> None:
    await ws.accept()
    overlay_clients.add(ws)
    try:
        await ws.send_json(state.overlay_payload())
        while True:
            await ws.receive_text()
    except WebSocketDisconnect:
        pass
    finally:
        overlay_clients.discard(ws)


@app.websocket("/ws/dashboard")
async def ws_dashboard(ws: WebSocket) -> None:
    await ws.accept()
    dashboard_clients.add(ws)
    try:
        await ws.send_json(state.dashboard_payload(get_available_avatars()))
        while True:
            await ws.receive_text()
    except WebSocketDisconnect:
        pass
    finally:
        dashboard_clients.discard(ws)


if __name__ == "__main__":
    import uvicorn

    uvicorn.run("backend.server:app", host=config.host, port=config.port, reload=False)
