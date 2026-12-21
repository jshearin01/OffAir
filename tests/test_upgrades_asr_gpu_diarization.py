"""Unit tests for the v2.2 upgrades:

1. New ASR models: Parakeet TDT 0.6B v2 & v3 (sherpa-onnx),
   distil-large-v3, and large-v3-turbo (faster-whisper).
2. Apple Silicon hardware acceleration: CoreMLExecutionProvider,
   sherpa_provider("darwin") == "coreml", optional mlx-whisper fast
   path + automatic faster-whisper fallback, active_compute_summary().
3. Faster post-meeting speaker processing: Silero VAD-gated Sherpa
   diarization (silence compaction + timeline remapping) and cached
   SherpaEres2NetEmbeddingExtractor with CPU fallback.
"""
from __future__ import annotations

import sys
import types
import wave
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from app import compute
from app.config import WHISPER_DEFAULT_MODEL, WHISPER_MODELS
from app.diarization.sherpa import (
    SHERPA_SAMPLE_RATE,
    SherpaDiarizer,
    _compact_speech_audio,
    _remap_turns_from_compact,
)
from app.speakers.embeddings import (
    SherpaEres2NetEmbeddingExtractor,
    clear_sherpa_extractor_cache,
)
from app.transcription.engine import (
    TranscriptionEngine,
    _MlxWhisperAdapter,
    whisper_model_cached,
)
from app.transcription.parakeet import (
    PARAKEET_MODELS,
    ParakeetModel,
    _segments_from_result,
    is_parakeet_model,
    parakeet_model_cached,
    parakeet_model_dir,
)


def _write_wav(path: Path, seconds: float, rate: int = 16000) -> Path:
    n = int(seconds * rate)
    t = np.arange(n, dtype=np.float32) / rate
    data = (0.2 * np.sin(2.0 * np.pi * 220.0 * t) * 32767.0).astype(np.int16)
    with wave.open(str(path), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(rate)
        wf.writeframes(data.tobytes())
    return path


# ---------------------------------------------------------------------------
# 1. Apple Silicon CoreML & Compute summary
# ---------------------------------------------------------------------------

def test_coreml_provider_and_sherpa_macos():
    assert compute.onnx_providers(
        True, ["CoreMLExecutionProvider", "CPUExecutionProvider"]
    ) == ["CoreMLExecutionProvider", "CPUExecutionProvider"]
    assert compute.onnx_providers(
        False, ["CoreMLExecutionProvider", "CPUExecutionProvider"]
    ) == ["CPUExecutionProvider"]
    assert compute.sherpa_provider(True, platform="darwin") == "coreml"
    assert compute.sherpa_provider(False, platform="darwin") == "cpu"


def test_active_compute_summary_states(monkeypatch):
    assert "disabled" in compute.active_compute_summary(False).lower()

    monkeypatch.setattr(compute, "mlx_whisper_available", lambda: True)
    monkeypatch.setattr(compute, "cuda_device_count", lambda: 0)
    monkeypatch.setattr(
        compute, "onnx_providers",
        lambda use_gpu=True: ["CoreMLExecutionProvider", "CPUExecutionProvider"],
    )
    summary = compute.active_compute_summary(True)
    assert "Apple Silicon MLX" in summary
    assert "Apple CoreML" in summary

    monkeypatch.setattr(compute, "mlx_whisper_available", lambda: False)
    monkeypatch.setattr(
        compute, "onnx_providers",
        lambda use_gpu=True: ["CPUExecutionProvider"],
    )
    assert "CPU" in compute.active_compute_summary(True)


# ---------------------------------------------------------------------------
# 2. New ASR models: Config, Cache checks, Parakeet TDT, MLX Whisper
# ---------------------------------------------------------------------------

def test_new_asr_models_in_config():
    assert WHISPER_DEFAULT_MODEL == "base"
    for name in (
        "parakeet-tdt-0.6b-v2",
        "parakeet-tdt-0.6b-v3",
        "distil-large-v3",
        "large-v3-turbo",
    ):
        assert name in WHISPER_MODELS
        info = WHISPER_MODELS[name]
        assert info["params"]
        assert info["size_mb"] > 0
        assert info["expected_30min_seconds"] > 0
        assert info["speed"]
        assert info["accuracy"]


def test_whisper_model_cached_new_repos_and_parakeet(tmp_path):
    # faster-whisper distil-large-v3 & large-v3-turbo hub repo names
    assert not whisper_model_cached("distil-large-v3", download_root=tmp_path)
    distil_bin = (
        tmp_path / "models--Systran--faster-distil-whisper-large-v3"
        / "snapshots" / "rev1" / "model.bin"
    )
    distil_bin.parent.mkdir(parents=True)
    distil_bin.write_bytes(b"1234")
    assert whisper_model_cached("distil-large-v3", download_root=tmp_path)

    turbo_bin = (
        tmp_path / "models--mobiuslabsgmbh--faster-whisper-large-v3-turbo"
        / "snapshots" / "rev1" / "model.bin"
    )
    turbo_bin.parent.mkdir(parents=True)
    turbo_bin.write_bytes(b"1234")
    assert whisper_model_cached("large-v3-turbo", download_root=tmp_path)

    # Parakeet cache detection checks all 4 required files
    assert is_parakeet_model("parakeet-tdt-0.6b-v2")
    assert is_parakeet_model("parakeet-tdt-0.6b-v3")
    assert not is_parakeet_model("distil-large-v3")
    assert not whisper_model_cached("parakeet-tdt-0.6b-v2", download_root=tmp_path)

    pdir = parakeet_model_dir("parakeet-tdt-0.6b-v2", download_root=tmp_path)
    pdir.mkdir(parents=True)
    spec = PARAKEET_MODELS["parakeet-tdt-0.6b-v2"]
    for key in ("encoder", "decoder", "joiner", "tokens"):
        (pdir / spec[key]).write_bytes(b"ok")
    assert parakeet_model_cached("parakeet-tdt-0.6b-v2", download_root=tmp_path)
    assert whisper_model_cached("parakeet-tdt-0.6b-v2", download_root=tmp_path)


def test_parakeet_segments_from_result_splits_punctuation_and_pauses():
    tokens = [
        "\u2581Hello", "\u2581team,", "\u2581welcome", "\u2581to",
        "\u2581the", "\u2581meeting.",
        "\u2581Let", "\u2581us", "\u2581begin.",
    ]
    timestamps = [0.2, 0.5, 0.9, 1.2, 1.5, 1.9, 4.5, 4.8, 5.1]
    segs = _segments_from_result(
        "Hello team, welcome to the meeting. Let us begin.",
        tokens,
        timestamps,
        chunk_offset=10.0,
        chunk_duration=8.0,
    )
    assert len(segs) == 2
    assert segs[0].text == "Hello team, welcome to the meeting."
    assert segs[0].start == pytest.approx(10.2)
    assert segs[1].text == "Let us begin."
    assert segs[1].start == pytest.approx(14.5)
    assert segs[1].end > segs[1].start

    # Fallback when tokens/timestamps are missing
    fallback = _segments_from_result(
        "Plain text only", [], [], chunk_offset=2.0, chunk_duration=3.0
    )
    assert len(fallback) == 1
    assert fallback[0].start == pytest.approx(2.0)
    assert fallback[0].end == pytest.approx(5.0)
    assert fallback[0].text == "Plain text only"


def test_parakeet_model_transcribe_chunks_and_cpu_fallback(tmp_path, monkeypatch):
    # 1. Chunking audio > 30 s produces chunks with exact offsets
    class _FakeStream:
        def __init__(self):
            self.samples = None
            self.result = None

        def accept_waveform(self, sr, samples):
            assert sr == 16000
            self.samples = samples

    class _FakeRecognizer:
        def __init__(self):
            self.calls = 0

        def create_stream(self):
            return _FakeStream()

        def decode_stream(self, stream):
            self.calls += 1
            stream.result = SimpleNamespace(
                text=f"Chunk {self.calls}.",
                tokens=[f"\u2581Chunk", f"\u2581{self.calls}."],
                timestamps=[0.1, 0.5],
            )

    fake_rec = _FakeRecognizer()
    model = ParakeetModel("parakeet-tdt-0.6b-v2", recognizer=fake_rec)
    audio = np.zeros(int(35.0 * 16000), dtype=np.float32)
    gen, info = model.transcribe(audio, language="en")
    segs = list(gen)
    assert fake_rec.calls == 2
    assert info.duration == pytest.approx(35.0)
    assert segs[0].start == pytest.approx(0.1)
    assert segs[1].start == pytest.approx(30.1)

    # 2. CPU fallback when GPU provider fails
    seen_providers: list[str] = []

    class _FakeOfflineRecognizer:
        @classmethod
        def from_transducer(cls, **kwargs):
            seen_providers.append(kwargs["provider"])
            if kwargs["provider"] != "cpu":
                raise RuntimeError("CoreML init failed")
            return fake_rec

    fake_sherpa = types.ModuleType("sherpa_onnx")
    fake_sherpa.OfflineRecognizer = _FakeOfflineRecognizer
    monkeypatch.setitem(sys.modules, "sherpa_onnx", fake_sherpa)
    monkeypatch.setattr(
        "app.transcription.parakeet.ensure_parakeet_model",
        lambda *_a, **_kw: {
            "encoder": tmp_path / "e.onnx",
            "decoder": tmp_path / "d.onnx",
            "joiner": tmp_path / "j.onnx",
            "tokens": tmp_path / "t.txt",
        },
    )
    monkeypatch.setattr(
        "app.transcription.parakeet.sherpa_provider",
        lambda use_gpu=True: "coreml" if use_gpu else "cpu",
    )

    p_model = ParakeetModel("parakeet-tdt-0.6b-v3", use_gpu=True)
    loaded = p_model._load_recognizer()
    assert loaded is fake_rec
    assert seen_providers == ["coreml", "cpu"]
    assert p_model.provider == "cpu"


def test_engine_routes_to_parakeet_and_mlx_with_fallback(tmp_path, monkeypatch):
    wav = _write_wav(tmp_path / "sample.wav", 2.0)

    # Parakeet routing
    class _FakeParakeetModel:
        def __init__(self, model_size, *, use_gpu=True, download_root=None):
            self.model_size = model_size
            self.use_gpu = use_gpu
            self.provider = "coreml" if use_gpu else "cpu"
            self.compute_type = "int8"

        def _load_recognizer(self):
            return object()

        def transcribe(self, audio_input, **_kw):
            return (
                iter([SimpleNamespace(start=0.0, end=1.2, text="Parakeet hello")]),
                SimpleNamespace(language="en"),
            )

    monkeypatch.setattr(
        "app.transcription.engine.ParakeetModel", _FakeParakeetModel
    )
    eng = TranscriptionEngine(
        model_size="parakeet-tdt-0.6b-v2", use_gpu=True, vad_enabled=False
    )
    res = eng.transcribe_file(wav)
    assert eng.device == "coreml"
    assert eng.compute_type == "int8"
    assert [s.text for s in res.segments] == ["Parakeet hello"]

    # MLX adapter + automatic fallback to faster-whisper when MLX fails at runtime
    fake_mlx_calls = []

    class _GoodMlx:
        @staticmethod
        def transcribe(audio_arg, **kwargs):
            fake_mlx_calls.append((audio_arg, kwargs))
            return {
                "language": "en",
                "segments": [{"start": 0.1, "end": 1.5, "text": "  MLX fast  "}],
            }

    adapter = _MlxWhisperAdapter("large-v3-turbo", mlx_module=_GoodMlx)
    segs_iter, info = adapter.transcribe(wav, language="en", initial_prompt="OffAir")
    segs = list(segs_iter)
    assert len(segs) == 1 and segs[0].text == "MLX fast"
    assert info.language == "en"
    assert fake_mlx_calls[0][1]["path_or_hf_repo"] == "mlx-community/whisper-large-v3-turbo"
    assert fake_mlx_calls[0][1]["initial_prompt"] == "OffAir"

    # Now test engine falling back from MLX to faster-whisper on runtime failure
    class _FailingMlx:
        @staticmethod
        def transcribe(_audio, **_kw):
            raise RuntimeError("Metal OOM")

    class _FakeFW:
        def transcribe(self, _audio, **_kw):
            return (
                iter([SimpleNamespace(start=0.0, end=1.0, text="CPU fallback ok")]),
                SimpleNamespace(language="en"),
            )

    monkeypatch.setattr(
        "app.transcription.engine.mlx_whisper_available", lambda: True
    )
    monkeypatch.setitem(sys.modules, "mlx_whisper", _FailingMlx)
    eng2 = TranscriptionEngine(
        model_size="distil-large-v3", use_gpu=True, vad_enabled=False
    )
    monkeypatch.setattr(
        eng2, "_load_faster_whisper",
        lambda: (setattr(eng2, "device", "cpu") or _FakeFW()),
    )
    res2 = eng2.transcribe_file(wav)
    assert eng2.device == "cpu"
    assert [s.text for s in res2.segments] == ["CPU fallback ok"]


# ---------------------------------------------------------------------------
# 3. VAD-Gated Sherpa Diarization & Cached ERes2Net Embeddings
# ---------------------------------------------------------------------------

def test_compact_speech_audio_and_remap_splits_across_gaps():
    sr = SHERPA_SAMPLE_RATE
    audio = np.ones(int(30.0 * sr), dtype=np.float32)
    regions = [(2.0, 6.0), (20.0, 25.0)]  # 9s speech out of 30s (70% silence)
    compact, intervals = _compact_speech_audio(
        audio, regions, sample_rate=sr, gap_seconds=0.25
    )
    # 4.0 + 0.25 + 5.0 = 9.25 seconds
    assert len(compact) == int(round(9.25 * sr))
    assert len(intervals) == 2
    assert intervals[0] == pytest.approx((0.0, 4.0, 2.0, 6.0))
    assert intervals[1] == pytest.approx((4.25, 9.25, 20.0, 25.0))

    # A turn cleanly inside region 0, plus a turn spanning the gap into region 1
    raw_turns = [
        (0.5, 2.5, 0),
        (3.0, 6.25, 1),  # spans [3.0, 4.0] in region 0 + gap + [4.25, 6.25] in region 1
    ]
    mapped = _remap_turns_from_compact(raw_turns, intervals)
    assert len(mapped) == 3
    assert mapped[0] == pytest.approx((2.5, 4.5, 0))
    assert mapped[1] == pytest.approx((5.0, 6.0, 1))
    assert mapped[2] == pytest.approx((20.0, 22.0, 1))


def test_sherpa_diarizer_vad_silence_skip_and_fallback(tmp_path):
    wav = _write_wav(tmp_path / "meeting.wav", 20.0)

    class _FakeSegList(list):
        def sort_by_start_time(self):
            return sorted(self, key=lambda s: s.start)

    class _RecordingDiarizer:
        def __init__(self, output_turns):
            self.received_lengths: list[int] = []
            self.output_turns = output_turns

        def process(self, samples):
            self.received_lengths.append(len(samples))
            return _FakeSegList(
                SimpleNamespace(start=s, end=e, speaker=sp)
                for s, e, sp in self.output_turns
            )

    # 1. Pure silence -> skips diarizer.process() completely
    rec_silent = _RecordingDiarizer([])
    d_silent = SherpaDiarizer(
        diarizer=rec_silent, vad_enabled=True, vad_detector=lambda _p, _a: []
    )
    res_silent = d_silent.diarize(wav)
    assert rec_silent.received_lengths == []
    assert res_silent.turns == []
    assert res_silent.speakers == []

    # 2. 60% silence -> compacts audio and remaps turns accurately
    rec_sparse = _RecordingDiarizer([(0.5, 3.5, 0), (4.75, 7.75, 2)])
    d_sparse = SherpaDiarizer(
        diarizer=rec_sparse,
        vad_enabled=True,
        vad_detector=lambda _p, _a: [(1.0, 5.0), (14.0, 18.0)],
    )
    res_sparse = d_sparse.diarize(wav)
    # 4s + 0.25s + 4s = 8.25s (far shorter than 20s)
    assert rec_sparse.received_lengths == [int(8.25 * 16000)]
    assert res_sparse.turns == [
        (pytest.approx(1.5), pytest.approx(4.5), "SPEAKER_00"),
        (pytest.approx(14.5), pytest.approx(17.5), "SPEAKER_01"),
    ]

    # 3. Continuous speech (<15% silence) -> passes full 20s audio through
    rec_dense = _RecordingDiarizer([(0.0, 19.0, 0)])
    d_dense = SherpaDiarizer(
        diarizer=rec_dense,
        vad_enabled=True,
        vad_detector=lambda _p, _a: [(0.5, 19.5)],
    )
    res_dense = d_dense.diarize(wav)
    assert rec_dense.received_lengths == [int(20.0 * 16000)]
    assert res_dense.turns == [(0.0, 19.0, "SPEAKER_00")]

    # 4. VAD unavailable (returns None) -> graceful fallback to full audio
    rec_fb = _RecordingDiarizer([(1.0, 3.0, 0)])
    d_fb = SherpaDiarizer(
        diarizer=rec_fb,
        vad_enabled=True,
        vad_detector=lambda _p, _a: None,
    )
    res_fb = d_fb.diarize(wav)
    assert rec_fb.received_lengths == [int(20.0 * 16000)]
    assert res_fb.turns == [(1.0, 3.0, "SPEAKER_00")]


def test_sherpa_eres2net_caches_extractor_and_falls_back_to_cpu(
    tmp_path, monkeypatch
):
    clear_sherpa_extractor_cache()
    created: list[str] = []

    class _FakeConfig:
        def __init__(self, *, model, num_threads, debug, provider):
            self.model = model
            self.num_threads = num_threads
            self.debug = debug
            self.provider = provider

        def validate(self):
            return True

    class _FakeExtractor:
        def __init__(self, cfg):
            created.append(cfg.provider)
            if cfg.provider != "cpu":
                raise RuntimeError("GPU provider unavailable")
            self.cfg = cfg

    fake_sherpa = types.ModuleType("sherpa_onnx")
    fake_sherpa.SpeakerEmbeddingExtractorConfig = _FakeConfig
    fake_sherpa.SpeakerEmbeddingExtractor = _FakeExtractor
    monkeypatch.setitem(sys.modules, "sherpa_onnx", fake_sherpa)
    monkeypatch.setattr(
        "app.speakers.embeddings.sherpa_provider",
        lambda use_gpu=True: "coreml" if use_gpu else "cpu",
    )

    model_file = tmp_path / "eres2net.onnx"
    model_file.write_bytes(b"fake")

    ext1 = SherpaEres2NetEmbeddingExtractor(model_path=model_file, use_gpu=True)
    ext2 = SherpaEres2NetEmbeddingExtractor(model_path=model_file, use_gpu=True)
    loaded1 = ext1._load()
    loaded2 = ext2._load()
    # First call tried coreml -> fell back to cpu; second call hit cache!
    assert created == ["coreml", "cpu"]
    assert loaded1 is loaded2

    clear_sherpa_extractor_cache()
    ext3 = SherpaEres2NetEmbeddingExtractor(model_path=model_file, use_gpu=True)
    ext3._load()
    assert created == ["coreml", "cpu", "coreml", "cpu"]
    clear_sherpa_extractor_cache()
