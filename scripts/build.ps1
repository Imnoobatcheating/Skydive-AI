$ErrorActionPreference = "Stop"
$root = Split-Path -Parent $PSScriptRoot

Write-Host "=== 1/3 Building standalone Python backend (PyInstaller) ===" -ForegroundColor Cyan
Set-Location "$root\backend"
& ".\.venv\Scripts\pyinstaller.exe" --noconfirm --clean skydive-backend.spec
if ($LASTEXITCODE -ne 0) {
    throw "PyInstaller backend build failed with exit code $LASTEXITCODE"
}

Write-Host "=== 2/3 Building React frontend + Electron main/preload ===" -ForegroundColor Cyan
Set-Location "$root\frontend"
$env:CSC_IDENTITY_AUTO_DISCOVERY = "false"
npm run build
if ($LASTEXITCODE -ne 0) {
    throw "Frontend/Electron TypeScript build failed with exit code $LASTEXITCODE"
}

Write-Host "=== 3/3 Packaging Windows x64 NSIS Installer ===" -ForegroundColor Cyan
npx electron-builder --win --x64 --publish never
if ($LASTEXITCODE -ne 0) {
    throw "electron-builder Windows packaging failed with exit code $LASTEXITCODE"
}

Write-Host "Build complete! Artifacts in $root\release" -ForegroundColor Green
Get-ChildItem "$root\release" -File | Select-Object Name, Length, LastWriteTime
