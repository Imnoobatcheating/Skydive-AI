$ErrorActionPreference = "Stop"
$root = Split-Path -Parent $PSScriptRoot
if (-not $env:SKYDIVE_API_TOKEN) {
    $env:SKYDIVE_API_TOKEN = [guid]::NewGuid().ToString("N")
}
$env:SKYDIVE_BACKEND_URL = "http://127.0.0.1:8765"
$env:VITE_DEV_SERVER_URL = "http://127.0.0.1:5173"

Start-Process powershell -ArgumentList "-NoExit", "-Command", "cd '$root\backend'; `$env:SKYDIVE_API_TOKEN='$env:SKYDIVE_API_TOKEN'; .\.venv\Scripts\python run_backend.py"
Start-Process powershell -ArgumentList "-NoExit", "-Command", "cd '$root\frontend'; npm run dev"
Start-Sleep -Seconds 3
Set-Location "$root\frontend"
npm run build
npm run electron
