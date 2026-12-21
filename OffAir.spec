# -*- mode: python ; coding: utf-8 -*-
"""Cross-platform PyInstaller build for OffAir (Windows, macOS, Linux; CPU-only).

Build from repo root inside the venv:
    pyinstaller --noconfirm OffAir.spec

Outputs:
* Windows: dist/OffAir/OffAir.exe  (then compiled by Inno Setup via OffAir.iss)
* macOS:   dist/OffAir.app         (packaged into OffAir-<ver>-macOS-arm64.dmg)
* Linux:   dist/OffAir/OffAir      (packaged into OffAir-<ver>-linux-x86_64.tar.gz)

Heavy opt-in packages (torch, pyannote.audio, speechbrain) are excluded on
every platform so the standalone bundle stays compact (~120–150 MB); the
default CPU pipeline (faster-whisper + sherpa-onnx + ONNX ECAPA) runs with
zero GPU/CUDA dependencies. See docs/PACKAGING.md.
"""
import re
import sys
from pathlib import Path
from PyInstaller.utils.hooks import collect_all

block_cipher = None

IS_WINDOWS = sys.platform == "win32"
IS_MACOS = sys.platform == "darwin"
IS_LINUX = sys.platform.startswith("linux")


def _read_app_version() -> str:
    pyproject = Path("pyproject.toml")
    if pyproject.is_file():
        m = re.search(
            r'^version\s*=\s*"([^"]+)"',
            pyproject.read_text(encoding="utf-8"),
            re.MULTILINE,
        )
        if m:
            return m.group(1)
    return "2.0.0"


def _safe_collect_all(pkg: str):
    try:
        return collect_all(pkg)
    except Exception:
        return [], [], []


APP_VERSION = _read_app_version()

# Core cross-platform native/data packages.
fw_datas, fw_binaries, fw_hidden = collect_all("faster_whisper")
ct2_datas, ct2_binaries, ct2_hidden = collect_all("ctranslate2")
av_datas, av_binaries, av_hidden = collect_all("av")
ort_datas, ort_binaries, ort_hidden = collect_all("onnxruntime")
sherpa_datas, sherpa_binaries, sherpa_hidden = collect_all("sherpa_onnx")
spk_datas, spk_binaries, spk_hidden = collect_all("speakeronnx")
sf_datas, sf_binaries, sf_hidden = collect_all("soundfile")
mcp_datas, mcp_binaries, mcp_hidden = collect_all("mcp")

# Platform-specific audio capture packages.
if IS_WINDOWS:
    pap_datas, pap_binaries, pap_hidden = collect_all("pyaudiowpatch")
    ct_datas, ct_binaries, ct_hidden = collect_all("comtypes")
    pycaw_datas, pycaw_binaries, pycaw_hidden = collect_all("pycaw")
    sd_datas, sd_binaries, sd_hidden = [], [], []
    sdd_datas, sdd_binaries, sdd_hidden = [], [], []
    platform_hidden = [
        "comtypes",
        "comtypes.client",
        "comtypes.gen",
        "pyaudiowpatch",
        "pycaw",
        "pycaw.pycaw",
        "win32com",
        "win32com.client",
        "pythoncom",
        "pywintypes",
    ]
    platform_excludes = ["sounddevice"]
else:
    pap_datas, pap_binaries, pap_hidden = [], [], []
    ct_datas, ct_binaries, ct_hidden = [], [], []
    pycaw_datas, pycaw_binaries, pycaw_hidden = [], [], []
    sd_datas, sd_binaries, sd_hidden = _safe_collect_all("sounddevice")
    sdd_datas, sdd_binaries, sdd_hidden = _safe_collect_all("_sounddevice_data")
    platform_hidden = [
        "sounddevice",
        "_sounddevice_data",
        "cffi",
        "app.audio.linux_capture",
        "app.audio.macos_capture",
    ]
    platform_excludes = [
        "pyaudiowpatch",
        "pycaw",
        "comtypes",
        "win32com",
        "pythoncom",
        "pywintypes",
    ]

a = Analysis(
    ["main.py"],
    pathex=["."],
    binaries=(
        fw_binaries + ct2_binaries + av_binaries + ort_binaries
        + sherpa_binaries + spk_binaries + sf_binaries + mcp_binaries
        + pap_binaries + ct_binaries + pycaw_binaries
        + sd_binaries + sdd_binaries
    ),
    datas=(
        fw_datas + ct2_datas + av_datas + ort_datas
        + sherpa_datas + spk_datas + sf_datas + mcp_datas
        + pap_datas + ct_datas + pycaw_datas
        + sd_datas + sdd_datas
        + [
            ("assets/offair.ico", "assets"),
            ("assets/offair-icon.png", "assets"),
            ("assets/checkmark.svg", "assets"),
            ("assets/chevron_down_light.svg", "assets"),
            ("assets/chevron_down_dark.svg", "assets"),
        ]
        + [("docs", "docs")]
    ),
    hiddenimports=(
        [
            "faster_whisper",
            "faster_whisper.transcribe",
            "faster_whisper.audio",
            "faster_whisper.vad",
            "faster_whisper.tokenizer",
            "ctranslate2",
            "av",
            "av.audio",
            "av.container",
            "onnxruntime",
            "sherpa_onnx",
            "app.transcription.parakeet",
            "speakeronnx",
            "soundfile",
            "numpy",
            "psutil",
            "PyQt6.QtMultimedia",
            "PyQt6.QtWidgets",
            "PyQt6.QtCore",
            "PyQt6.QtGui",
            "huggingface_hub",
            "certifi",
            "mcp",
            "mcp.server",
            "mcp.server.mcpserver",
            "mcp.server.stdio",
            "mcp.types",
            "mcp.shared",
        ]
        + platform_hidden
        + fw_hidden + ct2_hidden + av_hidden + ort_hidden
        + sherpa_hidden + spk_hidden + sf_hidden + mcp_hidden
        + pap_hidden + ct_hidden + pycaw_hidden
        + sd_hidden + sdd_hidden
    ),
    hookspath=[],
    hooksconfig={},
    runtime_hooks=[],
    excludes=[
        "torch",
        "torchaudio",
        "torchvision",
        "lightning",
        "pyannote",
        "pyannote.audio",
        "speechbrain",
        "scipy",
        "sklearn",
        "matplotlib",
        "pandas",
        "pytest",
        "tkinter",
    ] + platform_excludes,
    win_no_prefer_redirects=False,
    win_private_assemblies=False,
    cipher=block_cipher,
    noarchive=False,
)

pyz = PYZ(a.pure, a.zipped_data, cipher=block_cipher)

if IS_WINDOWS:
    exe = EXE(
        pyz,
        a.scripts,
        [],
        exclude_binaries=True,
        name="OffAir",
        debug=False,
        bootloader_ignore_signals=False,
        strip=False,
        upx=False,
        console=False,
        icon="assets/offair.ico",
    )
elif IS_MACOS:
    exe = EXE(
        pyz,
        a.scripts,
        [],
        exclude_binaries=True,
        name="OffAir",
        debug=False,
        bootloader_ignore_signals=False,
        strip=False,
        upx=False,
        console=False,
        icon="assets/offair.icns",
    )
else:
    exe = EXE(
        pyz,
        a.scripts,
        [],
        exclude_binaries=True,
        name="OffAir",
        debug=False,
        bootloader_ignore_signals=False,
        strip=False,
        upx=False,
        console=False,
    )

coll = COLLECT(
    exe,
    a.binaries,
    a.zipfiles,
    a.datas,
    strip=False,
    upx=False,
    upx_exclude=[],
    name="OffAir",
)

if IS_MACOS:
    app = BUNDLE(
        coll,
        name="OffAir.app",
        icon="assets/offair.icns",
        bundle_identifier="com.offair.app",
        info_plist={
            "CFBundleName": "OffAir",
            "CFBundleDisplayName": "OffAir",
            "CFBundleIdentifier": "com.offair.app",
            "CFBundleVersion": APP_VERSION,
            "CFBundleShortVersionString": APP_VERSION,
            "LSMinimumSystemVersion": "12.0",
            "NSHighResolutionCapable": True,
            "NSMicrophoneUsageDescription": (
                "OffAir needs access to your microphone to record and "
                "transcribe meetings locally on your Mac."
            ),
            "NSAudioCaptureUsageDescription": (
                "OffAir records audio locally to transcribe meetings and "
                "identify speakers on your Mac."
            ),
        },
    )
