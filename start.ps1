$ErrorActionPreference = "Stop"
Set-Location $PSScriptRoot

# Ensure local Ollama server is running for sarcasm / complex-emotion detection
$ollama = "$env:LOCALAPPDATA\Programs\Ollama\ollama.exe"
if (-not (Test-Path $ollama)) {
    $cmd = Get-Command ollama -ErrorAction SilentlyContinue
    if ($cmd) { $ollama = $cmd.Source } else { $ollama = $null }
}
if ($ollama) {
    try {
        Invoke-RestMethod -Uri "http://127.0.0.1:11434/api/tags" -TimeoutSec 2 | Out-Null
    } catch {
        Write-Host "Starting local Ollama server..." -ForegroundColor DarkCyan
        Start-Process -FilePath $ollama -ArgumentList "serve" -WindowStyle Hidden
        Start-Sleep -Seconds 2
    }
}

Write-Host "Starting Sai Local VTuber Studio..." -ForegroundColor Cyan
Write-Host "  Dashboard : http://127.0.0.1:8765/dashboard" -ForegroundColor Green
Write-Host "  OBS Source: http://127.0.0.1:8765/overlay" -ForegroundColor Yellow
Write-Host "  (Your camera stays 100% private inside this local Python process)" -ForegroundColor DarkGray
Write-Host ""

& ".\.venv\Scripts\python.exe" -m uvicorn backend.server:app --host 127.0.0.1 --port 8765
