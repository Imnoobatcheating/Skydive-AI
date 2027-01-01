$ErrorActionPreference = "Stop"
$root = Split-Path -Parent $PSScriptRoot

Write-Host "Setting up Skydive AI backend..." -ForegroundColor Cyan
Set-Location "$root\backend"
if (-not (Test-Path ".venv")) {
    python -m venv .venv
}
.\.venv\Scripts\pip install -r requirements.txt

Write-Host "Setting up Skydive AI frontend..." -ForegroundColor Cyan
Set-Location "$root\frontend"
npm install
if (-not (Test-Path "node_modules\electron\dist\electron.exe")) {
    Write-Host "Downloading Electron binary..." -ForegroundColor Yellow
    node node_modules/electron/install.js
    if (-not (Test-Path "node_modules\electron\dist\electron.exe")) {
        $zip = Get-ChildItem -Recurse "$env:LOCALAPPDATA\electron\Cache" -Filter "*electron*.zip" -ErrorAction SilentlyContinue | Select-Object -First 1 -ExpandProperty FullName
        if ($zip) {
            Remove-Item -Recurse -Force "node_modules\electron\dist" -ErrorAction SilentlyContinue
            Expand-Archive -Path $zip -DestinationPath "node_modules\electron\dist" -Force
            Set-Content -Path "node_modules\electron\path.txt" -Value "electron.exe" -NoNewline
        }
    }
}

Write-Host "Setup complete." -ForegroundColor Green
