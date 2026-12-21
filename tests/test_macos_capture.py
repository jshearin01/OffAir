"""Tests for macOS & cross-platform sounddevice capture, resampling, pre-roll,
MCP paths, and packaging assets."""
from __future__ import annotations

import struct
import sys
import time
import types
from pathlib import Path

import numpy as np
import pytest

import app.audio.devices as devices
import app.platform_info as platform_info
from app.audio.capture import CaptureState, create_dual_capture
from app.audio.linux_capture import (
    LINUX_MODE_MIC_ONLY,
    LinuxDualCapture,
    negotiate_sounddevice_format,
)
from app.audio.macos_capture import (
    MACOS_MODE_MIC_ONLY,
    MACOS_MODE_SYSTEM_LOOPBACK,
    MacOSDualCapture,
    MacOSMicCapture,
    MacOSSystemCapture,
)
from app.audio.mixer import _read_wav
from app.audio.preroll import PreRollBuffer
from app.audio.preroll_feeder import PreRollFeeder
from app.storage.source import detect_source
from app.ui.mcp_setup import (
    alternative_commands_hint,
    claude_desktop_config_path_hint,
    compute_server_command,
)

REPO = Path(__file__).resolve().parent.parent


class _FakeCoreAudioStream:
    """Stand-in for sounddevice.InputStream on macOS / Linux."""

    opened: list[dict] = []

    def __init__(self, *args, **kwargs):
        type(self).opened.append(dict(kwargs))
        self._channels = int(kwargs.get("channels", 1))
        self._rate = int(kwargs.get("samplerate", 48000))

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False

    def read(self, frames):
        # 440 Hz sine wave so resampled output is non-zero and measurable.
        t = np.arange(frames, dtype=np.float64) / self._rate
        mono = (np.sin(2 * np.pi * 440.0 * t) * 8000).astype(np.int16)
        if self._channels > 1:
            data = np.repeat(mono[:, None], self._channels, axis=1)
        else:
            data = mono[:, None]
        return data, False


def _fake_macos_sounddevice(*, mic=True, blackhole=True, supported_rate=48000,
                            supported_channels=1):
    sd = types.ModuleType("sounddevice")
    infos = []
    if mic:
        infos.append({
            "index": 0, "name": "MacBook Pro Microphone", "hostapi": 0,
            "max_input_channels": 2, "max_output_channels": 0,
            "default_samplerate": float(supported_rate),
        })
    if blackhole:
        infos.append({
            "index": 1, "name": "BlackHole 2ch", "hostapi": 0,
            "max_input_channels": 2, "max_output_channels": 2,
            "default_samplerate": float(supported_rate),
        })
    infos.append({
        "index": 2, "name": "MacBook Pro Speakers", "hostapi": 0,
        "max_input_channels": 0, "max_output_channels": 2,
        "default_samplerate": 48000.0,
    })

    def query_devices(device=None, kind=None, **_kwargs):
        if device is not None:
            for info in infos:
                if info["index"] == device:
                    return dict(info)
            raise ValueError(f"Unknown device {device}")
        if kind == "input":
            for info in infos:
                if info["max_input_channels"] > 0:
                    return dict(info)
            return {"index": 0}
        return [dict(info) for info in infos]

    def check_input_settings(device=None, channels=1, samplerate=48000, dtype="int16"):
        if int(samplerate) != int(supported_rate) or int(channels) != int(supported_channels):
            raise ValueError(
                f"Unsupported format {samplerate} Hz / {channels} ch")

    sd.query_devices = query_devices
    sd.check_input_settings = check_input_settings
    sd.default = types.SimpleNamespace(device=(0, 2))
    sd.InputStream = _FakeCoreAudioStream
    return sd


def test_macos_loopback_name_detection():
    for name in (
        "BlackHole 2ch",
        "BlackHole 16ch",
        "Loopback Audio",
        "Soundflower (2ch)",
        "VB-Cable",
        "Background Music",
    ):
        assert devices._is_macos_loopback_name(name), name
    for name in ("MacBook Pro Microphone", "AirPods Pro", "Shure MV7"):
        assert not devices._is_macos_loopback_name(name), name


def test_macos_device_enumeration_splits_mic_and_blackhole(monkeypatch):
    monkeypatch.setattr(sys, "platform", "darwin")
    monkeypatch.setitem(sys.modules, "sounddevice", _fake_macos_sounddevice())
    mics = devices.list_microphones()
    loops = devices.list_loopback_devices()
    assert [m.name for m in mics] == ["MacBook Pro Microphone"]
    assert [d.name for d in loops] == ["BlackHole 2ch"]
    assert loops[0].is_loopback is True
    info = platform_info.describe_capture_state()
    assert info.platform == "macos"
    assert info.backend == "macos-sounddevice"
    assert info.ready is True
    assert info.mic_only is False


def test_macos_describe_state_mic_only_mentions_blackhole(monkeypatch):
    monkeypatch.setattr(sys, "platform", "darwin")
    monkeypatch.setitem(sys.modules, "sounddevice",
                        _fake_macos_sounddevice(blackhole=False))
    info = platform_info.describe_capture_state()
    assert info.backend == "macos-sounddevice"
    assert info.ready is False
    assert info.mic_only is True
    assert "blackhole" in info.detail.lower()
    assert "blackhole" in platform_info.loopback_empty_message(info).lower()


def test_create_dual_capture_dispatches_macos(tmp_path, monkeypatch):
    monkeypatch.setattr(sys, "platform", "darwin")
    monkeypatch.setitem(sys.modules, "sounddevice", _fake_macos_sounddevice())
    dual = create_dual_capture(tmp_path, process_name="MSTeams")
    assert type(dual) is MacOSDualCapture
    assert dual.mode == MACOS_MODE_SYSTEM_LOOPBACK
    assert isinstance(dual.mic, MacOSMicCapture)
    assert isinstance(dual.system, MacOSSystemCapture)


def test_macos_and_linux_dictation_mode_uses_mic_only(tmp_path, monkeypatch):
    monkeypatch.setattr(sys, "platform", "darwin")
    monkeypatch.setitem(sys.modules, "sounddevice", _fake_macos_sounddevice())
    mac_dict = create_dual_capture(tmp_path / "mac", system_cls=None)
    assert type(mac_dict) is MacOSDualCapture
    assert mac_dict.system is None
    assert mac_dict.mode == MACOS_MODE_MIC_ONLY

    monkeypatch.setattr(sys, "platform", "linux")
    lin_dict = create_dual_capture(tmp_path / "lin", system_cls=None)
    assert type(lin_dict) is LinuxDualCapture
    assert lin_dict.system is None
    assert lin_dict.mode == LINUX_MODE_MIC_ONLY


def test_macos_capture_negotiates_24khz_stereo_and_resamples_to_48khz_mono(
        tmp_path, monkeypatch):
    """Simulates Bluetooth/AirPods or 44.1 kHz / 2ch BlackHole devices."""
    monkeypatch.setattr(sys, "platform", "darwin")
    sd = _fake_macos_sounddevice(supported_rate=24000, supported_channels=2)
    monkeypatch.setitem(sys.modules, "sounddevice", sd)
    _FakeCoreAudioStream.opened = []

    rate, ch = negotiate_sounddevice_format(
        sd, device_index=0, requested_rate=48000, requested_channels=1)
    assert (rate, ch) == (24000, 2)

    cap = MacOSMicCapture(tmp_path / "mic.wav", device_index=0, sample_rate=48000)
    cap.start()
    time.sleep(0.15)
    out = cap.stop()
    assert cap.state == CaptureState.STOPPED
    assert cap.stream_sample_rate == 24000
    assert cap.stream_channels == 2
    samples, wav_rate = _read_wav(out)
    assert wav_rate == 48000
    assert len(samples) > 0
    assert np.max(np.abs(samples)) > 100


def test_macos_preroll_feeder_streams_via_sounddevice(monkeypatch):
    monkeypatch.setattr(sys, "platform", "darwin")
    sd = _fake_macos_sounddevice(supported_rate=44100, supported_channels=2)
    monkeypatch.setitem(sys.modules, "sounddevice", sd)
    _FakeCoreAudioStream.opened = []

    buf = PreRollBuffer(seconds=10.0, sample_rate=48000)
    feeder = PreRollFeeder(buf, sample_rate=48000, chunk_frames=1024)
    assert feeder.start() is True
    time.sleep(0.12)
    feeder.stop()
    drained_mic = buf.drain("mic")
    assert len(drained_mic) > 0
    assert any(o["samplerate"] == 44100 and o["channels"] == 2
               for o in _FakeCoreAudioStream.opened)


def test_macos_process_names_and_source_detection(monkeypatch):
    monkeypatch.setattr(sys, "platform", "darwin")
    names = platform_info.default_process_names()
    assert "MSTeams" in names
    assert detect_source("MSTeams")[0] == "teams"
    assert detect_source("zoom.us")[0] == "zoom"
    assert detect_source("Safari")[0] == "browser"
    assert detect_source("Arc")[0] == "browser"


def test_mcp_setup_paths_adapt_per_platform(monkeypatch):
    monkeypatch.setattr(sys, "platform", "darwin")
    assert "Library/Application Support/Claude" in claude_desktop_config_path_hint()
    assert "/Applications/OffAir.app" in alternative_commands_hint(
        compute_server_command())

    monkeypatch.setattr(sys, "platform", "linux")
    assert ".config/Claude" in claude_desktop_config_path_hint()
    assert ".local/share/OffAir" in alternative_commands_hint(
        compute_server_command())


def test_macos_icns_and_cross_platform_spec_present():
    icns = REPO / "assets" / "offair.icns"
    assert icns.is_file(), "assets/offair.icns missing"
    data = icns.read_bytes()
    assert data[:4] == b"icns"
    total_len = struct.unpack_from(">I", data, 4)[0]
    assert total_len == len(data)
    assert b"ic10" in data and b"ic08" in data

    spec = (REPO / "OffAir.spec").read_text(encoding="utf-8")
    assert "BUNDLE(" in spec
    assert "NSMicrophoneUsageDescription" in spec
    assert "assets/offair.icns" in spec
    assert (REPO / "packaging" / "linux" / "install.sh").is_file()
    assert (REPO / "packaging" / "linux" / "offair.desktop").is_file()
