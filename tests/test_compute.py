"""Graphics-card provider selection (app/compute.py, Dec 6 2026).

CPU-first contract: with the setting off, or with no GPU provider
package installed, every selection is exactly the historical CPU
one. With a GPU provider present it is preferred, CPU stays as
fallback, and a GPU session that fails — or silently engages only
the CPU — is logged, never hidden.
"""
from __future__ import annotations

import logging

import pytest

from app.compute import (
    create_onnx_session,
    onnx_providers,
    sherpa_provider,
    whisper_device,
)
from app.config import AppConfig, config_from_settings, settings_to_dict

GPU_AVAILABLE = ["DmlExecutionProvider", "CUDAExecutionProvider",
                 "CPUExecutionProvider"]


# ---------------------------------------------------------- ONNX providers
def test_onnx_providers_off_is_cpu_only():
    assert onnx_providers(False, GPU_AVAILABLE) == ["CPUExecutionProvider"]


def test_onnx_providers_no_gpu_installed_is_cpu_only():
    assert onnx_providers(True, ["CPUExecutionProvider"]) == [
        "CPUExecutionProvider"]
    assert onnx_providers(True, []) == ["CPUExecutionProvider"]


def test_onnx_providers_preference_order_directml_first():
    assert onnx_providers(True, GPU_AVAILABLE) == [
        "DmlExecutionProvider", "CUDAExecutionProvider",
        "CPUExecutionProvider"]


def test_onnx_providers_webgpu_and_cuda():
    assert onnx_providers(
        True, ["WebGpuExecutionProvider", "CPUExecutionProvider"]) == [
        "WebGpuExecutionProvider", "CPUExecutionProvider"]
    assert onnx_providers(
        True, ["CUDAExecutionProvider", "CPUExecutionProvider"]) == [
        "CUDAExecutionProvider", "CPUExecutionProvider"]


# ---------------------------------------------------------- session creation
class _FakeSession:
    def __init__(self, providers):
        self._providers = providers

    def get_providers(self):
        return list(self._providers)


def test_session_gpu_engaged_is_logged(caplog):
    def factory(path, providers):
        return _FakeSession(providers)

    with caplog.at_level(logging.INFO, logger="offair.compute"):
        session = create_onnx_session(
            "m.onnx", use_gpu=True, label="Test model",
            available=GPU_AVAILABLE, session_factory=factory)
    assert session.get_providers()[0] == "DmlExecutionProvider"
    assert "running on graphics card via DmlExecutionProvider" \
        in caplog.text


def test_session_silent_cpu_fallback_warns(caplog):
    def factory(path, providers):
        return _FakeSession(["CPUExecutionProvider"])  # GPU ignored

    with caplog.at_level(logging.WARNING, logger="offair.compute"):
        create_onnx_session(
            "m.onnx", use_gpu=True, label="Test model",
            available=GPU_AVAILABLE, session_factory=factory)
    assert "only" in caplog.text and "running on CPU" in caplog.text


def test_session_gpu_failure_retries_cpu(caplog):
    calls = []

    def factory(path, providers):
        calls.append(list(providers))
        if providers != ["CPUExecutionProvider"]:
            raise RuntimeError("no such device")
        return _FakeSession(providers)

    with caplog.at_level(logging.WARNING, logger="offair.compute"):
        session = create_onnx_session(
            "m.onnx", use_gpu=True, label="Test model",
            available=GPU_AVAILABLE, session_factory=factory)
    assert session.get_providers() == ["CPUExecutionProvider"]
    assert len(calls) == 2 and calls[1] == ["CPUExecutionProvider"]
    assert "falling back to CPU" in caplog.text
    assert "no such device" in caplog.text


def test_session_cpu_failure_propagates():
    def factory(path, providers):
        raise RuntimeError("corrupt model")

    with pytest.raises(RuntimeError, match="corrupt model"):
        create_onnx_session(
            "m.onnx", use_gpu=False, label="Test model",
            available=GPU_AVAILABLE, session_factory=factory)


def test_session_cpu_only_path_unchanged(caplog):
    seen = {}

    def factory(path, providers):
        seen["providers"] = providers
        return _FakeSession(providers)

    with caplog.at_level(logging.INFO, logger="offair.compute"):
        create_onnx_session(
            "m.onnx", use_gpu=True, label="Test model",
            available=["CPUExecutionProvider"],
            session_factory=factory)
    assert seen["providers"] == ["CPUExecutionProvider"]
    assert "running on CPU" in caplog.text


# ---------------------------------------------------------- sherpa / whisper
def test_sherpa_provider_strings():
    assert sherpa_provider(False) == "cpu"
    assert sherpa_provider(False, platform="win32") == "cpu"
    assert sherpa_provider(True, platform="win32") == "directml"
    assert sherpa_provider(True, platform="linux") == "cuda"


def test_whisper_device_cpu_unless_cuda_present():
    assert whisper_device(False, cuda_count=1) == ("cpu", "int8")
    assert whisper_device(True, cuda_count=0) == ("cpu", "int8")
    assert whisper_device(True, cuda_count=1) == (
        "cuda", "int8_float16")


def test_engine_cuda_load_failure_falls_back_to_cpu(monkeypatch, caplog):
    """A CUDA load failure retries CPU/int8 and says so in the log."""
    import sys
    import types

    from app.transcription import engine as engine_mod

    calls = []

    class FakeWhisperModel:
        def __init__(self, size, device, compute_type, download_root):
            calls.append((device, compute_type))
            if device == "cuda":
                raise RuntimeError("CUDA driver missing")

    fake = types.ModuleType("faster_whisper")
    fake.WhisperModel = FakeWhisperModel
    monkeypatch.setitem(sys.modules, "faster_whisper", fake)
    monkeypatch.setattr(engine_mod, "whisper_device",
                        lambda use_gpu: ("cuda", "int8_float16"))
    if hasattr(engine_mod, "verify_cached_whisper_model"):
        monkeypatch.setattr(engine_mod, "verify_cached_whisper_model",
                            lambda *a, **k: None)
    eng = engine_mod.TranscriptionEngine(model_size="tiny", use_gpu=True)
    with caplog.at_level(logging.WARNING, logger="offair.transcription"):
        eng._load_model()
    assert calls == [("cuda", "int8_float16"), ("cpu", "int8")]
    assert eng.device == "cpu" and eng.compute_type == "int8"
    assert "falling back to CPU" in caplog.text


def test_engine_use_gpu_off_never_touches_cuda(monkeypatch):
    import sys
    import types

    from app.transcription import engine as engine_mod

    calls = []

    class FakeWhisperModel:
        def __init__(self, size, device, compute_type, download_root):
            calls.append((device, compute_type))

    fake = types.ModuleType("faster_whisper")
    fake.WhisperModel = FakeWhisperModel
    monkeypatch.setitem(sys.modules, "faster_whisper", fake)
    if hasattr(engine_mod, "verify_cached_whisper_model"):
        monkeypatch.setattr(engine_mod, "verify_cached_whisper_model",
                            lambda *a, **k: None)
    eng = engine_mod.TranscriptionEngine(model_size="tiny", use_gpu=False)
    eng._load_model()
    assert calls == [("cpu", "int8")]
    assert eng.device == "cpu"


# ---------------------------------------------------------- settings
def test_use_gpu_defaults_on_and_persists():
    assert AppConfig().use_gpu is True
    data = settings_to_dict(AppConfig(use_gpu=False))
    assert data["use_gpu"] is False
    assert config_from_settings(data).use_gpu is False
    assert config_from_settings({"use_gpu": True}).use_gpu is True
    # A settings file from before the setting existed: default on.
    assert config_from_settings({}).use_gpu is True
