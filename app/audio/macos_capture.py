"""macOS capture backend — CoreAudio microphone + virtual loopback via sounddevice.

Counterpart to the Windows WASAPI backend (:mod:`app.audio.capture`) and
Linux PipeWire/PulseAudio backend (:mod:`app.audio.linux_capture`).

* **Microphone** — any CoreAudio input device (MacBook Pro Microphone,
  AirPods, USB mics) via PortAudio / ``sounddevice`` (the PyPI wheel on
  macOS bundles ``libportaudio.dylib`` out of the box). Native sample
  rates (e.g. 16/24 kHz Bluetooth, 44.1 kHz USB) are negotiated and
  resampled cleanly to 48 kHz mono.
* **System audio** — any macOS virtual loopback driver exposed as an
  input device (BlackHole ``brew install blackhole-2ch``, Loopback
  Audio, Soundflower, VB-Cable, Background Music). Like WASAPI loopback
  it is system-wide, not per-app.
* **Mic-only mode** — when no virtual loopback device is installed (or
  when Dictation mode passes ``system_cls=None``), :class:`MacOSDualCapture`
  records the microphone immediately and writes an empty valid
  ``system.wav`` with ``mode="macos-mic-only"`` so mic recording and
  Dictation work out of the box with zero extra driver setup.
"""
from __future__ import annotations

import logging
import sys
from pathlib import Path

from app.audio.capture import DualCapture
from app.audio.devices import default_loopback, load_sounddevice, sounddevice_status
from app.audio.linux_capture import LinuxSounddeviceCapture
from app.config import SAMPLE_RATE

logger = logging.getLogger("offair.macos_capture")

MACOS_MODE_SYSTEM_LOOPBACK = "macos-system-loopback"
MACOS_MODE_MIC_ONLY = "macos-mic-only"
_UNSET = object()

LOOPBACK_WARNING = (
    "System audio comes from a macOS virtual loopback device (e.g. "
    "BlackHole or Loopback), which is system-wide — mute other apps "
    "for a clean remote track.")
MIC_ONLY_WARNING = (
    "No macOS virtual loopback device (such as BlackHole) was found, so "
    "only the microphone is being recorded and system.wav will be empty. "
    "For system audio, install BlackHole (`brew install blackhole-2ch`) "
    "and route audio through a Multi-Output Device in Audio MIDI Setup.")


class MacOSSounddeviceCapture(LinuxSounddeviceCapture):
    """One macOS CoreAudio channel (mic or virtual loopback) via sounddevice."""

    def _require_hardware(self) -> None:
        if sys.platform != "darwin":
            raise RuntimeError(
                "The macOS sounddevice backend runs on macOS only "
                f"(this machine is {sys.platform}).")
        if load_sounddevice() is None:
            raise RuntimeError(
                "macOS capture needs sounddevice. "
                f"{sounddevice_status()} "
                "Install with `pip install sounddevice` and restart OffAir.")
        if self.kind == "system" and self.device_index is None:
            raise RuntimeError(
                "No macOS virtual loopback device selected — system audio "
                "cannot be recorded without a virtual loopback driver such "
                "as BlackHole (`brew install blackhole-2ch`).")


class MacOSMicCapture(MacOSSounddeviceCapture):
    kind = "mic"


class MacOSSystemCapture(MacOSSounddeviceCapture):
    """System audio from a macOS virtual loopback driver (e.g. BlackHole)."""

    kind = "system"
    mode = MACOS_MODE_SYSTEM_LOOPBACK
    warning = LOOPBACK_WARNING

    def __init__(self, output_path: str | Path, *,
                 process_name: str = "MSTeams",
                 process_names: list[str] | None = None, **kwargs) -> None:
        super().__init__(output_path, **kwargs)
        self.process_name = process_name
        self.process_names = process_names or [process_name]


class MacOSDualCapture(DualCapture):
    """Mic + macOS virtual loopback capture together, plus the combined mix.

    Picks the default virtual loopback device (BlackHole / Loopback /
    Soundflower / VB-Cable) when the caller does not pass one; when none
    is installed (or when ``system_cls=None`` is passed for Dictation)
    it degrades cleanly to ``macos-mic-only`` mode.
    """

    def __init__(self, session_dir: str | Path, *,
                 mic_device_index: int | None = None,
                 loopback_device_index: int | None = None,
                 process_name: str = "MSTeams",
                 sample_rate: int = SAMPLE_RATE,
                 mic_level_callback=None,
                 system_level_callback=None,
                 chunk_source_factory=None,
                 system_cls=_UNSET) -> None:
        if system_cls is None:
            super().__init__(
                session_dir,
                mic_device_index=mic_device_index,
                loopback_device_index=None,
                process_name=process_name,
                sample_rate=sample_rate,
                mic_level_callback=mic_level_callback,
                system_level_callback=system_level_callback,
                chunk_source_factory=chunk_source_factory,
                mic_cls=MacOSMicCapture,
                system_cls=None,
                mode=MACOS_MODE_MIC_ONLY,
                warning=None)
            return
        if loopback_device_index is None:
            loop = default_loopback()
            if loop is not None:
                loopback_device_index = loop.index
        if loopback_device_index is None:
            super().__init__(
                session_dir,
                mic_device_index=mic_device_index,
                loopback_device_index=None,
                process_name=process_name,
                sample_rate=sample_rate,
                mic_level_callback=mic_level_callback,
                system_level_callback=system_level_callback,
                chunk_source_factory=chunk_source_factory,
                mic_cls=MacOSMicCapture,
                system_cls=None,
                mode=MACOS_MODE_MIC_ONLY,
                warning=MIC_ONLY_WARNING)
            logger.warning("MacOSDualCapture: %s", MIC_ONLY_WARNING)
        else:
            super().__init__(
                session_dir,
                mic_device_index=mic_device_index,
                loopback_device_index=loopback_device_index,
                process_name=process_name,
                sample_rate=sample_rate,
                mic_level_callback=mic_level_callback,
                system_level_callback=system_level_callback,
                chunk_source_factory=chunk_source_factory,
                mic_cls=MacOSMicCapture,
                system_cls=(MacOSSystemCapture if system_cls is _UNSET else system_cls),
                mode=MACOS_MODE_SYSTEM_LOOPBACK,
                warning=LOOPBACK_WARNING)
