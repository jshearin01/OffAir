"""Pinned model-artifact verification tests — no network, no real models.

Every download path in OffAir (sherpa, MiniLM, tinyfix, and the
faster-whisper cache check) is exercised with mocked transports:
corrupt, truncated, and HTML-block-page payloads must be discarded
and re-downloaded; a valid cache must be used with no download
attempt at all; and a failed verification must preserve the
previous good copy. Real-model behaviour is unchanged — these
tests never touch ~/.offair/models.
"""
from __future__ import annotations

import hashlib
import io
import sys
import tarfile
import types
import urllib.error
import urllib.request
from pathlib import Path

import pytest

from app.model_artifacts import (
    ArtifactVerificationError,
    artifact_is_valid,
    contains_markup,
    install_verified,
    sha256_file,
    verify_artifact,
)


def _digest(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


# ------------------------------------------------------------ shared helper ---

def test_contains_markup_detects_block_pages():
    assert contains_markup(b"<!DOCTYPE html><html><head></head>")
    assert contains_markup(b"<HTML><BODY>blocked</BODY></HTML>")
    assert contains_markup(b"\n\n  <html><body>proxy</body></html>")
    assert contains_markup(b"\xef\xbb\xbf<!doctype html>")
    assert contains_markup(b"<?xml version=\"1.0\"?><html>")
    assert contains_markup(b"<head><title>Blocked</title></head>")


def test_contains_markup_rejects_real_artifact_bytes():
    # ONNX protobuf, bzip2, and text artifacts never start this way.
    assert not contains_markup(b"\x08\x03\x12\x00model")
    assert not contains_markup(b"BZh9" + b"\x00" * 100)
    assert not contains_markup(b"[PAD]\n[UNK]\n[CLS]\n")
    assert not contains_markup(b"the quick brown fox")
    assert not contains_markup(b"")


def test_sha256_and_verify_round_trip(tmp_path):
    path = tmp_path / "model.bin"
    path.write_bytes(b"good-model-bytes")
    assert sha256_file(path) == _digest(b"good-model-bytes")
    verify_artifact(path, expected_bytes=len(b"good-model-bytes"),
                    expected_sha256=_digest(b"good-model-bytes"))
    assert artifact_is_valid(path, expected_bytes=len(b"good-model-bytes"),
                             expected_sha256=_digest(b"good-model-bytes"))


def test_verify_rejects_wrong_size_hash_and_markup(tmp_path):
    path = tmp_path / "model.bin"
    path.write_bytes(b"good-model-bytes")
    with pytest.raises(ArtifactVerificationError, match="unexpected size"):
        verify_artifact(path, expected_bytes=999)
    with pytest.raises(ArtifactVerificationError, match="hash check"):
        verify_artifact(path, expected_sha256="0" * 64)
    html = tmp_path / "page.bin"
    html.write_bytes(b"<!DOCTYPE html><title>blocked</title>")
    with pytest.raises(ArtifactVerificationError, match="HTML page"):
        verify_artifact(html)
    assert not artifact_is_valid(html)
    assert not artifact_is_valid(tmp_path / "missing.bin")
    assert not artifact_is_valid(path, expected_bytes=1)


def test_install_verified_replaces_only_after_verification(tmp_path):
    dest = tmp_path / "model.bin"
    dest.write_bytes(b"previous-good-copy")
    tmp = tmp_path / "model.bin.part"
    tmp.write_bytes(b"corrupt")
    with pytest.raises(ArtifactVerificationError):
        install_verified(tmp, dest, expected_sha256=_digest(b"good"))
    assert dest.read_bytes() == b"previous-good-copy"
    assert not tmp.exists()
    tmp.write_bytes(b"good")
    install_verified(tmp, dest, expected_sha256=_digest(b"good"))
    assert dest.read_bytes() == b"good"
    assert not tmp.exists()


# ------------------------------------------------------------------- sherpa ---

from app.diarization import sherpa as sherpa_mod  # noqa: E402
from app.diarization.sherpa import (  # noqa: E402
    EMBEDDING_MODEL_FILE,
    SEGMENTATION_MODEL_FILE,
    SEGMENTATION_TARBALL,
    SherpaModelError,
    _download,
    check_availability,
    ensure_sherpa_models,
)

GOOD_EMB = b"fake-embedding-model-bytes"
GOOD_SEG = b"fake-segmentation-model-bytes"
GOOD_TARBALL_PAYLOAD = b"fake-tarball-bytes"


def _patch_sherpa_pins(monkeypatch):
    """Point the sherpa pins at small fake payloads (same mechanism
    as production, just smaller files)."""
    monkeypatch.setattr(sherpa_mod, "EMBEDDING_MODEL_BYTES", len(GOOD_EMB))
    monkeypatch.setattr(sherpa_mod, "EMBEDDING_MODEL_SHA256",
                        _digest(GOOD_EMB))
    monkeypatch.setattr(sherpa_mod, "SEGMENTATION_MODEL_BYTES",
                        len(GOOD_SEG))
    monkeypatch.setattr(sherpa_mod, "SEGMENTATION_MODEL_SHA256",
                        _digest(GOOD_SEG))
    monkeypatch.setattr(sherpa_mod, "SEGMENTATION_TARBALL_BYTES",
                        len(GOOD_TARBALL_PAYLOAD))
    monkeypatch.setattr(sherpa_mod, "SEGMENTATION_TARBALL_SHA256",
                        _digest(GOOD_TARBALL_PAYLOAD))


class _FakeSherpaResponse:
    def __init__(self, payload: bytes):
        self._payload = payload
        self.headers = {"Content-Length": str(len(payload))}

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False

    def read(self, size=-1):
        if not self._payload:
            return b""
        chunk, self._payload = self._payload[:size], self._payload[size:]
        return chunk


def _mock_sherpa_opener(monkeypatch, payload_by_name, calls):
    """Serve one payload per requested filename; record every open."""

    class _FakeOpener:
        def open(self, url):
            calls.append(url)
            name = url.rsplit("/", 1)[-1]
            return _FakeSherpaResponse(payload_by_name[name])

    monkeypatch.setattr(urllib.request, "build_opener",
                        lambda *a, **k: _FakeOpener())


def _make_tarball(path: Path, model_bytes: bytes) -> None:
    seg_dir = "sherpa-onnx-pyannote-segmentation-3-0"
    with tarfile.open(path, "w:bz2") as tf:
        info = tarfile.TarInfo(f"{seg_dir}/{SEGMENTATION_MODEL_FILE}")
        info.size = len(model_bytes)
        tf.addfile(info, io.BytesIO(model_bytes))


def test_sherpa_valid_cache_uses_no_download(monkeypatch, tmp_path):
    _patch_sherpa_pins(monkeypatch)
    seg_dir = tmp_path / "sherpa-onnx-pyannote-segmentation-3-0"
    seg_dir.mkdir()
    (seg_dir / SEGMENTATION_MODEL_FILE).write_bytes(GOOD_SEG)
    (tmp_path / EMBEDDING_MODEL_FILE).write_bytes(GOOD_EMB)
    calls: list = []
    _mock_sherpa_opener(monkeypatch, {}, calls)
    seg, emb = ensure_sherpa_models(model_dir=tmp_path)
    assert seg.read_bytes() == GOOD_SEG
    assert emb.read_bytes() == GOOD_EMB
    assert calls == []


def test_sherpa_corrupt_cached_embedding_discarded_and_redownloaded(
        monkeypatch, tmp_path):
    _patch_sherpa_pins(monkeypatch)
    seg_dir = tmp_path / "sherpa-onnx-pyannote-segmentation-3-0"
    seg_dir.mkdir()
    (seg_dir / SEGMENTATION_MODEL_FILE).write_bytes(GOOD_SEG)
    # Same size, wrong bytes: only the hash can catch this.
    (tmp_path / EMBEDDING_MODEL_FILE).write_bytes(b"X" * len(GOOD_EMB))
    calls: list = []
    _mock_sherpa_opener(
        monkeypatch, {EMBEDDING_MODEL_FILE: GOOD_EMB}, calls)
    _seg, emb = ensure_sherpa_models(model_dir=tmp_path)
    assert emb.read_bytes() == GOOD_EMB
    assert len(calls) == 1


def test_sherpa_truncated_cached_embedding_redownloaded(
        monkeypatch, tmp_path):
    _patch_sherpa_pins(monkeypatch)
    seg_dir = tmp_path / "sherpa-onnx-pyannote-segmentation-3-0"
    seg_dir.mkdir()
    (seg_dir / SEGMENTATION_MODEL_FILE).write_bytes(GOOD_SEG)
    (tmp_path / EMBEDDING_MODEL_FILE).write_bytes(GOOD_EMB[:4])
    calls: list = []
    _mock_sherpa_opener(
        monkeypatch, {EMBEDDING_MODEL_FILE: GOOD_EMB}, calls)
    _seg, emb = ensure_sherpa_models(model_dir=tmp_path)
    assert emb.read_bytes() == GOOD_EMB
    assert len(calls) == 1


def test_sherpa_html_block_page_cache_discarded(monkeypatch, tmp_path):
    _patch_sherpa_pins(monkeypatch)
    seg_dir = tmp_path / "sherpa-onnx-pyannote-segmentation-3-0"
    seg_dir.mkdir()
    (seg_dir / SEGMENTATION_MODEL_FILE).write_bytes(GOOD_SEG)
    # Right size, HTML leading bytes: only the markup sniff
    # distinguishes this from a merely corrupt file.
    page = b"<!DOCTYPE html><title>blocked</title>"
    page = page + b" " * (len(GOOD_EMB) - len(page))
    (tmp_path / EMBEDDING_MODEL_FILE).write_bytes(page)
    calls: list = []
    _mock_sherpa_opener(
        monkeypatch, {EMBEDDING_MODEL_FILE: GOOD_EMB}, calls)
    _seg, emb = ensure_sherpa_models(model_dir=tmp_path)
    assert emb.read_bytes() == GOOD_EMB
    assert len(calls) == 1


def test_sherpa_tarball_extracted_and_verified(monkeypatch, tmp_path):
    _patch_sherpa_pins(monkeypatch)
    (tmp_path / EMBEDDING_MODEL_FILE).write_bytes(GOOD_EMB)
    tarball = tmp_path / SEGMENTATION_TARBALL
    _make_tarball(tarball, GOOD_SEG)
    # The tarball on disk is not the pinned payload (it is a real
    # tarball holding the pinned model), so pin the tarball to
    # its own actual hash for this test.
    monkeypatch.setattr(sherpa_mod, "SEGMENTATION_TARBALL_BYTES",
                        tarball.stat().st_size)
    monkeypatch.setattr(sherpa_mod, "SEGMENTATION_TARBALL_SHA256",
                        sha256_file(tarball))
    calls: list = []
    _mock_sherpa_opener(monkeypatch, {}, calls)
    seg, _emb = ensure_sherpa_models(model_dir=tmp_path)
    assert seg.read_bytes() == GOOD_SEG
    assert calls == []


def test_sherpa_bad_extraction_rejected_and_keeps_no_model(
        monkeypatch, tmp_path):
    _patch_sherpa_pins(monkeypatch)
    (tmp_path / EMBEDDING_MODEL_FILE).write_bytes(GOOD_EMB)
    tarball = tmp_path / SEGMENTATION_TARBALL
    _make_tarball(tarball, b"X" * len(GOOD_SEG))  # wrong hash
    monkeypatch.setattr(sherpa_mod, "SEGMENTATION_TARBALL_BYTES",
                        tarball.stat().st_size)
    monkeypatch.setattr(sherpa_mod, "SEGMENTATION_TARBALL_SHA256",
                        sha256_file(tarball))
    with pytest.raises(SherpaModelError, match="failed verification"):
        ensure_sherpa_models(model_dir=tmp_path)
    seg = (tmp_path / "sherpa-onnx-pyannote-segmentation-3-0"
           / SEGMENTATION_MODEL_FILE)
    assert not seg.exists()


def test_sherpa_failed_download_preserves_previous_good_copy(
        monkeypatch, tmp_path):
    dest = tmp_path / "model.onnx"
    dest.write_bytes(b"previous-good-copy")
    _mock_sherpa_opener(monkeypatch, {"model.onnx": b"corrupt-payload"},
                        [])
    with pytest.raises(SherpaModelError, match="failed verification"):
        _download("https://example.invalid/model.onnx", dest,
                  expected_bytes=len(b"corrupt-payload"),
                  expected_sha256=_digest(b"good-payload"))
    assert dest.read_bytes() == b"previous-good-copy"
    assert not list(tmp_path.glob("*.part"))


def test_sherpa_html_download_rejected(monkeypatch, tmp_path):
    dest = tmp_path / "model.onnx"
    page = b"<!DOCTYPE html><title>blocked</title>"
    _mock_sherpa_opener(monkeypatch, {"model.onnx": page}, [])
    with pytest.raises(SherpaModelError, match="HTML page"):
        _download("https://example.invalid/model.onnx", dest,
                  expected_bytes=len(page))
    assert not dest.exists()


def test_sherpa_check_availability_requires_valid_models(
        monkeypatch, tmp_path):
    _patch_sherpa_pins(monkeypatch)
    seg_dir = tmp_path / "sherpa-onnx-pyannote-segmentation-3-0"
    seg_dir.mkdir()
    (seg_dir / SEGMENTATION_MODEL_FILE).write_bytes(GOOD_SEG)
    (tmp_path / EMBEDDING_MODEL_FILE).write_bytes(b"X" * len(GOOD_EMB))
    info = check_availability(model_dir=tmp_path)
    assert info["models_present"] is False
    assert info["ready"] is False
    (tmp_path / EMBEDDING_MODEL_FILE).write_bytes(GOOD_EMB)
    info = check_availability(model_dir=tmp_path)
    assert info["models_present"] is True


# ------------------------------------------------------------------- MiniLM ---

from app.storage import semantic_search as sem_mod  # noqa: E402
from app.storage.semantic_search import (  # noqa: E402
    MiniLMEmbedder,
    ModelDownloadError,
    SEMANTIC_VOCAB_FILE,
)

GOOD_VOCAB = b"[PAD]\n[UNK]\n[CLS]\n[SEP]\nthe\n"
GOOD_QUINT8 = b"fake-minilm-quint8-model-bytes"


def _patch_minilm_pins(monkeypatch):
    monkeypatch.setattr(
        sem_mod, "SEMANTIC_MODEL_SPECS", {
            "onnx/model_quint8_avx2.onnx": (len(GOOD_QUINT8),
                                            _digest(GOOD_QUINT8)),
            "onnx/model.onnx": (len(GOOD_QUINT8), _digest(GOOD_QUINT8)),
            "vocab.txt": (len(GOOD_VOCAB), _digest(GOOD_VOCAB)),
        })
    monkeypatch.setattr(sem_mod, "SEMANTIC_MODEL_FILES",
                        ("onnx/model_quint8_avx2.onnx",))


class _FakeHFResponse:
    def __init__(self, payload: bytes):
        self._payload = payload
        self.headers = {"Content-Length": str(len(payload))}

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False

    def read(self, size=-1):
        if not self._payload:
            return b""
        chunk, self._payload = self._payload[:size], self._payload[size:]
        return chunk


def _mock_hf(monkeypatch, payload_by_name, calls):
    def _fake_urlopen(request, timeout=None):
        calls.append(request.full_url)
        name = request.full_url.rsplit("/", 1)[-1]
        if name == "model_quint8_avx2.onnx":
            name = "onnx/model_quint8_avx2.onnx"
        return _FakeHFResponse(payload_by_name[name])

    monkeypatch.setattr(urllib.request, "urlopen", _fake_urlopen)


def _valid_minilm_dir(tmp_path):
    (tmp_path / SEMANTIC_VOCAB_FILE).write_bytes(GOOD_VOCAB)
    (tmp_path / "model_quint8_avx2.onnx").write_bytes(GOOD_QUINT8)
    return tmp_path


def test_minilm_valid_cache_uses_no_download(monkeypatch, tmp_path):
    _patch_minilm_pins(monkeypatch)
    embedder = MiniLMEmbedder(model_dir=_valid_minilm_dir(tmp_path))
    calls: list = []
    _mock_hf(monkeypatch, {}, calls)
    assert embedder.ensure_downloaded().name == "model_quint8_avx2.onnx"
    assert calls == []


def test_minilm_offline_with_valid_cache_still_works(monkeypatch, tmp_path):
    _patch_minilm_pins(monkeypatch)
    embedder = MiniLMEmbedder(model_dir=_valid_minilm_dir(tmp_path))

    def _boom(*args, **kwargs):
        raise urllib.error.URLError("offline (test)")

    monkeypatch.setattr(urllib.request, "urlopen", _boom)
    assert embedder.ensure_downloaded().name == "model_quint8_avx2.onnx"


def test_minilm_corrupt_model_discarded_and_redownloaded(
        monkeypatch, tmp_path):
    _patch_minilm_pins(monkeypatch)
    _valid_minilm_dir(tmp_path)
    (tmp_path / "model_quint8_avx2.onnx").write_bytes(
        b"X" * len(GOOD_QUINT8))
    calls: list = []
    _mock_hf(monkeypatch,
             {"onnx/model_quint8_avx2.onnx": GOOD_QUINT8}, calls)
    embedder = MiniLMEmbedder(model_dir=tmp_path)
    assert embedder.ensure_downloaded().read_bytes() == GOOD_QUINT8
    assert len(calls) == 1


def test_minilm_truncated_vocab_redownloaded(monkeypatch, tmp_path):
    _patch_minilm_pins(monkeypatch)
    _valid_minilm_dir(tmp_path)
    (tmp_path / SEMANTIC_VOCAB_FILE).write_bytes(GOOD_VOCAB[:4])
    calls: list = []
    _mock_hf(monkeypatch, {"vocab.txt": GOOD_VOCAB}, calls)
    embedder = MiniLMEmbedder(model_dir=tmp_path)
    assert embedder.ensure_downloaded().name == "model_quint8_avx2.onnx"
    assert (tmp_path / SEMANTIC_VOCAB_FILE).read_bytes() == GOOD_VOCAB
    assert calls == [f"https://huggingface.co/{sem_mod.SEMANTIC_MODEL_REPO}"
                     f"/resolve/main/vocab.txt"]


def test_minilm_html_vocab_discarded(monkeypatch, tmp_path):
    _patch_minilm_pins(monkeypatch)
    _valid_minilm_dir(tmp_path)
    page = b"<html><body>blocked</body></html>"
    page = page + b" " * (len(GOOD_VOCAB) - len(page))
    (tmp_path / SEMANTIC_VOCAB_FILE).write_bytes(page)
    calls: list = []
    _mock_hf(monkeypatch, {"vocab.txt": GOOD_VOCAB}, calls)
    embedder = MiniLMEmbedder(model_dir=tmp_path)
    assert embedder.ensure_downloaded().name == "model_quint8_avx2.onnx"
    assert (tmp_path / SEMANTIC_VOCAB_FILE).read_bytes() == GOOD_VOCAB


def test_minilm_failed_verification_preserves_good_copy(
        monkeypatch, tmp_path):
    _patch_minilm_pins(monkeypatch)
    embedder = MiniLMEmbedder(model_dir=tmp_path)
    local = tmp_path / "model_quint8_avx2.onnx"
    local.write_bytes(GOOD_QUINT8)
    calls: list = []
    _mock_hf(monkeypatch,
             {"onnx/model_quint8_avx2.onnx": b"corrupt-payload"}, calls)
    with pytest.raises(ModelDownloadError, match="failed verification"):
        embedder._download("onnx/model_quint8_avx2.onnx", local)
    assert local.read_bytes() == GOOD_QUINT8
    assert not list(tmp_path.glob("*.tmp"))


def test_minilm_html_download_rejected(monkeypatch, tmp_path):
    _patch_minilm_pins(monkeypatch)
    embedder = MiniLMEmbedder(model_dir=tmp_path)
    local = tmp_path / "model_quint8_avx2.onnx"
    page = b"<!DOCTYPE html><title>blocked</title>"
    calls: list = []
    _mock_hf(monkeypatch, {"onnx/model_quint8_avx2.onnx": page}, calls)
    with pytest.raises(ModelDownloadError, match="failed verification"):
        embedder._download("onnx/model_quint8_avx2.onnx", local)
    assert not local.exists()


# ------------------------------------------------------------------ tinyfix ---

from app.transcription import tinyfix as tinyfix_mod  # noqa: E402
from app.transcription.tinyfix import (  # noqa: E402
    TinyfixUnavailableError,
    _download_file,
    ensure_model_files,
)

GOOD_TINYFIX = b"fake-tinyfix-model-bytes"


def _mock_tinyfix_urlopen(monkeypatch, payload):
    class _FakeResponse:
        def __init__(self):
            self._payload = payload
            self.headers = {"Content-Length": str(len(payload))}

        def __enter__(self):
            return self

        def __exit__(self, *exc):
            return False

        def read(self, size=-1):
            if not self._payload:
                return b""
            chunk, self._payload = self._payload[:size], \
                self._payload[size:]
            return chunk

    monkeypatch.setattr(urllib.request, "urlopen",
                        lambda *a, **k: _FakeResponse())


def test_tinyfix_download_preserves_good_copy_on_hash_failure(
        monkeypatch, tmp_path):
    dest = tmp_path / "wrong-word.onnx"
    dest.write_bytes(GOOD_TINYFIX)
    _mock_tinyfix_urlopen(monkeypatch, b"corrupt-payload")
    with pytest.raises(TinyfixUnavailableError, match="verification"):
        _download_file("https://example.invalid/wrong-word.onnx", dest,
                       _digest(GOOD_TINYFIX))
    assert dest.read_bytes() == GOOD_TINYFIX
    assert not list(tmp_path.glob("*.part"))


def test_tinyfix_html_download_rejected(monkeypatch, tmp_path):
    dest = tmp_path / "wrong-word.onnx"
    _mock_tinyfix_urlopen(
        monkeypatch, b"<!DOCTYPE html><title>blocked</title>")
    with pytest.raises(TinyfixUnavailableError, match="HTML page"):
        _download_file("https://example.invalid/wrong-word.onnx", dest,
                       _digest(GOOD_TINYFIX))
    assert not dest.exists()


def test_tinyfix_markup_cache_is_redownloaded(monkeypatch, tmp_path):
    target = tmp_path / "models"
    target.mkdir()
    fake_files = (("wrong-word.onnx", _digest(GOOD_TINYFIX)),)
    monkeypatch.setattr(tinyfix_mod, "MODEL_FILES", fake_files)
    monkeypatch.setattr(tinyfix_mod, "_models_root", lambda: target)
    page = b"<html><body>blocked</body></html>"
    (target / "wrong-word.onnx").write_bytes(page)
    _mock_tinyfix_urlopen(monkeypatch, GOOD_TINYFIX)
    # certifi import inside _download_file is fine either way;
    # the URL is never actually fetched (urlopen is mocked).
    assert ensure_model_files() == target
    assert (target / "wrong-word.onnx").read_bytes() == GOOD_TINYFIX


# ----------------------------------------------------------- faster-whisper ---

from app.transcription import engine as engine_mod  # noqa: E402
from app.transcription.engine import (  # noqa: E402
    TranscriptionEngine,
    verify_cached_whisper_model,
    whisper_model_cached,
)

GOOD_WHISPER_BIN = b"fake-whisper-model-bin-bytes"


def _whisper_cache(tmp_path, content: bytes) -> Path:
    root = tmp_path / "hub"
    snap = (root / "models--Systran--faster-whisper-base"
            / "snapshots" / "rev1")
    snap.mkdir(parents=True)
    (snap / "model.bin").write_bytes(content)
    return root


def _patch_whisper_pin(monkeypatch):
    monkeypatch.setitem(engine_mod.WHISPER_MODEL_BIN_SPECS, "base",
                        (len(GOOD_WHISPER_BIN), _digest(GOOD_WHISPER_BIN)))


def test_whisper_verify_accepts_valid_cache(monkeypatch, tmp_path):
    _patch_whisper_pin(monkeypatch)
    root = _whisper_cache(tmp_path, GOOD_WHISPER_BIN)
    verify_cached_whisper_model("base", download_root=root)
    assert whisper_model_cached("base", download_root=root) is True


def test_whisper_verify_rejects_corrupt_cache(monkeypatch, tmp_path):
    _patch_whisper_pin(monkeypatch)
    root = _whisper_cache(tmp_path, b"X" * len(GOOD_WHISPER_BIN))
    with pytest.raises(RuntimeError, match="failed verification"):
        verify_cached_whisper_model("base", download_root=root)


def test_whisper_verify_fails_open_without_cache(monkeypatch, tmp_path):
    _patch_whisper_pin(monkeypatch)
    verify_cached_whisper_model("base", download_root=tmp_path / "empty")
    verify_cached_whisper_model("unknown-size",
                                download_root=tmp_path / "empty")


def test_whisper_verify_fails_open_with_multiple_snapshots(
        monkeypatch, tmp_path):
    _patch_whisper_pin(monkeypatch)
    root = _whisper_cache(tmp_path, GOOD_WHISPER_BIN)
    snap2 = (root / "models--Systran--faster-whisper-base"
             / "snapshots" / "rev2")
    snap2.mkdir()
    (snap2 / "model.bin").write_bytes(b"X" * len(GOOD_WHISPER_BIN))
    # Two snapshots: no single file can be blamed, so verification
    # stays out of the way rather than false-positiving.
    verify_cached_whisper_model("base", download_root=root)


def _install_fake_faster_whisper(monkeypatch):
    module = types.ModuleType("faster_whisper")
    created = {}

    class _FakeWhisperModel:
        def __init__(self, *args, **kwargs):
            created["args"] = args
            created["kwargs"] = kwargs

    module.WhisperModel = _FakeWhisperModel
    monkeypatch.setitem(sys.modules, "faster_whisper", module)
    return created


def test_whisper_load_verifies_cache_before_use(monkeypatch, tmp_path):
    _patch_whisper_pin(monkeypatch)
    root = _whisper_cache(tmp_path, GOOD_WHISPER_BIN)
    _install_fake_faster_whisper(monkeypatch)
    engine = TranscriptionEngine(model_size="base", download_root=root)
    assert engine._load_model() is not None


def test_whisper_load_rejects_corrupt_cache(monkeypatch, tmp_path):
    _patch_whisper_pin(monkeypatch)
    root = _whisper_cache(tmp_path, b"X" * len(GOOD_WHISPER_BIN))
    _install_fake_faster_whisper(monkeypatch)
    engine = TranscriptionEngine(model_size="base", download_root=root)
    with pytest.raises(RuntimeError, match="failed verification"):
        engine._load_model()
    assert engine._model is None


def test_whisper_load_skips_verification_for_injected_model(
        monkeypatch, tmp_path):
    _patch_whisper_pin(monkeypatch)
    root = _whisper_cache(tmp_path, b"X" * len(GOOD_WHISPER_BIN))
    engine = TranscriptionEngine(model_size="base", download_root=root,
                                 model=object())
    assert engine._load_model() is not None
