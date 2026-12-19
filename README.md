# Sai Local AI-Reactive VTuber Studio

A 100% local, privacy-first VTuber overlay built around **Sai (Paper Lily)** with 9 custom emotion sprites, private webcam facial tracking, vocal prosody analysis, and local Whisper + Ollama sarcasm/complex-emotion detection.

## Quick Start

1. **Launch the app** (double-click `start.bat` or run it from terminal):
   ```powershell
   .\start.bat
   ```
2. **Open your private control dashboard** (keep on your second monitor or off-stream):
   - `http://127.0.0.1:8765/dashboard`
3. **Add the transparent avatar to OBS Studio (without turning on your camera in OBS!):**
   - In OBS, go to **Sources → `+` → Browser**.
   - Set **URL** to: `http://127.0.0.1:8765/overlay`
   - Set **Width** `720`, **Height** `720` (transparent background is automatic).
   - Never add a Video Capture Device (webcam) to OBS — your webcam stays strictly local inside Python.

## Enabling Full Local Ollama Sarcasm Detection (Optional Upgrade)

The app already includes a local multimodal sarcasm/complex-emotion classifier out of the box (powered by `faster-whisper` + vocal prosody + facial cues). To upgrade it to full local LLM reasoning on your RTX 3050 (6 GB VRAM):

1. Install Ollama from [ollama.com](https://ollama.com/download/windows) (or run `winget install Ollama.Ollama`).
2. Pull a fast 3B model (~2 GB VRAM, leaves plenty of headroom for games + OBS):
   ```powershell
   ollama pull qwen2.5:3b
   ```
3. Restart (or wait ~20 seconds) — the dashboard pill will automatically switch from `Ollama: offline (using local fallback)` to `Ollama: ready (qwen2.5:3b)`.

## Controls & Calibration
- **Resting Face Calibration:** Look at your monitor with your normal relaxed expression and click **Calibrate Resting Face** (3.5 seconds). Saves to `calibration.json`.
- **Keyboard Shortcuts (in Dashboard):** Keys `1`–`9` lock individual emotions; `0` returns to **Auto Mode**.
- **Re-normalizing Avatars:** If you ever add or swap images in `assets/raw/`, run:
  ```powershell
  .\.venv\Scripts\python.exe scripts\normalize_avatars.py
  ```
