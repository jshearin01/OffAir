"""Silero VAD gate tests — synthetic audio, fake model/session.

No model download, no network: the ONNX session and the
Whisper model are fakes, and the model-absent fallback is
exercised by making the download fail.
"""
from __future__ import annotations

import wave
from pathlib import Path

import numpy as np
import pytest

from app.config import (
    VAD_DEFAULT_ENABLED,
    AppConfig,
    config_from_settings,
    settings_to_dict,
)
from app.transcription import vad
from app.transcription.engine import TranscriptionEngine


def _write_wav(path: Path, samples: np.ndarray, rate: int = 16000) -> Path:
    pcm = (np.clip(samples, -1.0, 1.0) * 32767).astype("<i2")
    with wave.open(str(path), "wb") as wav:
        wav.setnchannels(1)
        wav.setsampwidth(2)
        wav.setframerate(rate)
        wav.writeframes(pcm.tobytes())
    return path


class _FakeSession:
    """Speech probability 0.9 on loud frames, 0.05 on quiet ones."""

    def run(self, _outputs, inputs):
        frame = inputs["input"]
        loud = float(np.abs(frame).max()) > 0.1
        return (np.array([[0.9 if loud else 0.05]], dtype=np.float32),
                inputs["state"])


# ------------------------------------------------------------ regions --

def test_probabilities_to_regions_pads_and_merges():
    # 32 ms windows: speech at 1.00-2.00 s and 2.50-3.00 s
    # (gap 0.5 s, merged), blip at 5.00 s (one window, dropped
    # by the 160 ms minimum).
    probs = [0.05] * 200
    for i in range(31, 63):
        probs[i] = 0.9
    for i in range(78, 94):
        probs[i] = 0.9
    probs[156] = 0.9
    regions = vad.probabilities_to_regions(probs, duration_seconds=6.4)
    assert len(regions) == 1
    start, end = regions[0]
    assert start == pytest.approx(31 * 0.032 - 0.30, abs=0.01)
    assert end == pytest.approx(94 * 0.032 + 0.30, abs=0.01)


def test_probabilities_to_regions_keeps_long_silence_split():
    probs = [0.05] * 400
    for i in range(31, 63):
        probs[i] = 0.9
    for i in range(200, 232):
        probs[i] = 0.9
    regions = vad.probabilities_to_regions(probs, duration_seconds=12.8)
    assert len(regions) == 2
    assert regions[0][1] < regions[1][0]


def test_speech_probabilities_on_synthetic_speech_and_silence():
    silence = np.zeros(16000, dtype=np.float32)
    speech = (0.5 * np.sin(
        2 * np.pi * 220 * np.arange(16000) / 16000)).astype(np.float32)
    samples = np.concatenate([silence, speech, silence])
    probs = vad.speech_probabilities(samples, session=_FakeSession())
    regions = vad.probabilities_to_regions(probs, duration_seconds=3.0)
    assert len(regions) == 1
    assert regions[0][0] == pytest.approx(0.7, abs=0.1)
    assert regions[0][1] == pytest.approx(2.3, abs=0.1)


def test_digital_silence_needs_no_model(tmp_path, monkeypatch):
    def _boom():
        raise AssertionError("model must not be consulted")

    monkeypatch.setattr(vad, "ensure_model", _boom)
    wav = _write_wav(tmp_path / "silence.wav",
                     np.zeros(16000 * 2, dtype=np.float32))
    assert vad.speech_regions(wav) == []


def test_model_absent_falls_back_to_whole_file(tmp_path, monkeypatch):
    def _unavailable():
        raise vad.VadUnavailableError("offline")

    monkeypatch.setattr(vad, "ensure_model", _unavailable)
    speech = (0.5 * np.sin(
        2 * np.pi * 220 * np.arange(16000) / 16000)).astype(np.float32)
    wav = _write_wav(tmp_path / "speech.wav", speech)
    # None = caller transcribes the whole file, as before.
    assert vad.speech_regions(wav) is None


def test_quiet_audio_is_not_ruled_out_without_model(monkeypatch):
    # Only digital silence may be ruled out without the model:
    # near-silent but non-zero audio with no model falls back.
    def _unavailable():
        raise vad.VadUnavailableError("offline")

    monkeypatch.setattr(vad, "ensure_model", _unavailable)
    quiet = np.full(16000, 1e-5, dtype=np.float32)
    assert vad.speech_regions("unused.wav", samples=quiet) is None


# ------------------------------------------------------------- engine --

class _FakeRaw:
    def __init__(self, start, end, text):
        self.start, self.end, self.text = start, end, text


class _FakeModel:
    def __init__(self):
        self.calls = []

    def transcribe(self, audio, language="en", beam_size=5):
        self.calls.append(audio)
        return iter([_FakeRaw(0.5, 1.5, "hello")]), {}


def _speech_wav(tmp_path) -> Path:
    speech = (0.5 * np.sin(
        2 * np.pi * 220 * np.arange(16000 * 10) / 16000)
    ).astype(np.float32)
    return _write_wav(tmp_path / "a.wav", speech)


def test_engine_remaps_region_timestamps(tmp_path):
    model = _FakeModel()
    engine = TranscriptionEngine(
        model_size="tiny", model=model, vad_enabled=True,
        vad_detector=lambda path, samples: [(2.0, 4.0), (7.0, 9.0)])
    result = engine.transcribe_file(_speech_wav(tmp_path))
    assert [(s.start, s.end, s.text) for s in result.segments] == [
        (2.5, 3.5, "hello"), (7.5, 8.5, "hello")]
    # Region passes feed decoded samples, not the file path.
    assert all(isinstance(c, np.ndarray) for c in model.calls)
    assert [len(c) for c in model.calls] == [32000, 32000]


def test_engine_fallback_is_whole_file(tmp_path):
    model = _FakeModel()
    engine = TranscriptionEngine(
        model_size="tiny", model=model, vad_enabled=True,
        vad_detector=lambda path, samples: None)
    result = engine.transcribe_file(_speech_wav(tmp_path))
    assert [(s.start, s.end) for s in result.segments] == [(0.5, 1.5)]
    assert model.calls == [str(tmp_path / "a.wav")]


def test_engine_no_speech_transcribes_nothing(tmp_path):
    model = _FakeModel()
    engine = TranscriptionEngine(
        model_size="tiny", model=model, vad_enabled=True,
        vad_detector=lambda path, samples: [])
    result = engine.transcribe_file(_speech_wav(tmp_path))
    assert result.segments == []
    assert model.calls == []


def test_engine_vad_off_by_default_with_injected_model(tmp_path):
    model = _FakeModel()
    engine = TranscriptionEngine(model_size="tiny", model=model)
    assert engine.vad_enabled is False
    engine.transcribe_file(_speech_wav(tmp_path))
    assert model.calls == [str(tmp_path / "a.wav")]


def test_engine_use_vad_false_opts_out(tmp_path):
    model = _FakeModel()
    engine = TranscriptionEngine(
        model_size="tiny", model=model, vad_enabled=True,
        vad_detector=lambda path, samples: [(2.0, 4.0)])
    engine.transcribe_file(_speech_wav(tmp_path), use_vad=False)
    assert model.calls == [str(tmp_path / "a.wav")]


# ------------------------------------------------------------- config --

def test_vad_config_default_and_roundtrip():
    assert VAD_DEFAULT_ENABLED is True
    assert AppConfig().vad_enabled is True
    data = settings_to_dict(AppConfig(vad_enabled=False))
    assert data["vad_enabled"] is False
    assert config_from_settings(data).vad_enabled is False
    assert config_from_settings({}).vad_enabled is True
