# -*- mode: python ; coding: utf-8 -*-
from PyInstaller.utils.hooks import collect_data_files, collect_dynamic_libs, collect_submodules

hidden_imports = [
    "uvicorn.logging",
    "uvicorn.loops",
    "uvicorn.loops.auto",
    "uvicorn.protocols",
    "uvicorn.protocols.http",
    "uvicorn.protocols.http.auto",
    "uvicorn.protocols.http.h11_impl",
    "uvicorn.protocols.websockets",
    "uvicorn.protocols.websockets.auto",
    "uvicorn.lifespan",
    "uvicorn.lifespan.on",
    "keyring.backends.Windows",
    "win32timezone",
    "comtypes",
    "uiautomation",
    "mss",
    "pyautogui",
    "pytesseract",
    "cv2",
    "PIL",
    "httpx",
    "websockets",
    "multipart",
]
hidden_imports += collect_submodules("app")
hidden_imports += collect_submodules("keyring.backends")

uia_binaries = collect_dynamic_libs("uiautomation")
uia_datas = collect_data_files("uiautomation", include_py_files=False)

a = Analysis(
    ["run_backend.py"],
    pathex=["."],
    binaries=uia_binaries,
    datas=uia_datas,
    hiddenimports=hidden_imports,
    hookspath=[],
    hooksconfig={},
    runtime_hooks=[],
    excludes=["pytest", "tkinter", "matplotlib", "scipy"],
    noarchive=False,
)
pyz = PYZ(a.pure)

exe = EXE(
    pyz,
    a.scripts,
    [],
    exclude_binaries=True,
    name="skydive-backend",
    debug=False,
    bootloader_ignore_signals=False,
    strip=False,
    upx=False,
    console=True,
    disable_windowed_traceback=False,
)

coll = COLLECT(
    exe,
    a.binaries,
    a.datas,
    strip=False,
    upx=False,
    name="skydive-backend",
)
