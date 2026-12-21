"""NVIDIA Parakeet TDT 0.6B transcription via sherpa-onnx (int8 ONNX).

Provides a drop-in :class:`ParakeetModel` exposing the same
``.transcribe(audio_input, ...) -> (segments_iter, info)`` interface as
``faster_whisper.WhisperModel`` so :class:`app.transcription.engine.TranscriptionEngine`,
Silero VAD gating, cancellation, progress reporting, and near-live
chunking all work identically with zero new dependencies.

Models (public GitHub releases from ``k2-fsa/sherpa-onnx``, Apache 2.0,
no Hugging Face token required, downloaded once on first use into
``~/.offair/models/sherpa-asr/``):

* ``parakeet-tdt-0.6b-v2`` — English flagship (~460 MB int8 ONNX)
* ``parakeet-tdt-0.6b-v3`` — Multilingual 25 European languages (~466 MB int8 ONNX)
"""
from __future__ import annotations

import logging
import os
import shutil
import ssl
import tarfile
import tempfile
import urllib.error
import urllib.request
import uuid
from pathlib import Path
from types import SimpleNamespace
from typing import Iterator

import numpy as np

from app.compute import log_sherpa_provider, sherpa_provider
from app.config import SHERPA_ASR_MODEL_DIR
from app.model_artifacts import ArtifactVerificationError, verify_artifact

logger = logging.getLogger("offair.transcription.parakeet")

PARAKEET_SAMPLE_RATE: int = 16000
PARAKEET_CHUNK_SECONDS: float = 30.0
PARAKEET_PAUSE_SPLIT_SECONDS: float = 1.2
PARAKEET_MAX_SEGMENT_SECONDS: float = 12.0
PARAKEET_MIN_SENTENCE_SPLIT_SECONDS: float = 1.5
PARAKEET_MIN_SENTENCE_WORDS: int = 5

PARAKEET_RELEASE_BASE = (
    "https://github.com/k2-fsa/sherpa-onnx/releases/download/asr-models"
)

PARAKEET_MODELS: dict[str, dict] = {
    "parakeet-tdt-0.6b-v2": {
        "dirname": "sherpa-onnx-nemo-parakeet-tdt-0.6b-v2-int8",
        "tarball": "sherpa-onnx-nemo-parakeet-tdt-0.6b-v2-int8.tar.bz2",
        "tarball_bytes": 482_440_461,
        "encoder": "encoder.int8.onnx",
        "decoder": "decoder.int8.onnx",
        "joiner": "joiner.int8.onnx",
        "tokens": "tokens.txt",
        "language": "en",
    },
    "parakeet-tdt-0.6b-v3": {
        "dirname": "sherpa-onnx-nemo-parakeet-tdt-0.6b-v3-int8",
        "tarball": "sherpa-onnx-nemo-parakeet-tdt-0.6b-v3-int8.tar.bz2",
        "tarball_bytes": 488_251_891,
        "encoder": "encoder.int8.onnx",
        "decoder": "decoder.int8.onnx",
        "joiner": "joiner.int8.onnx",
        "tokens": "tokens.txt",
        "language": "multi",
    },
}


class ParakeetModelError(RuntimeError):
    """Raised when a Parakeet ONNX model cannot be downloaded or loaded."""


def is_parakeet_model(model_size: str) -> bool:
    """True when ``model_size`` is handled by the sherpa-onnx Parakeet backend."""
    return model_size in PARAKEET_MODELS


def parakeet_model_dir(model_size: str,
                       download_root: str | Path | None = None) -> Path:
    """Local directory holding the extracted ONNX files for ``model_size``."""
    spec = PARAKEET_MODELS.get(model_size)
    if spec is None:
        raise ValueError(
            f"Unknown Parakeet model {model_size!r}; supported: "
            f"{sorted(PARAKEET_MODELS)}"
        )
    base = Path(download_root) if download_root else SHERPA_ASR_MODEL_DIR
    return base / spec["dirname"]


def _required_model_paths(model_size: str,
                          download_root: str | Path | None = None
                          ) -> dict[str, Path]:
    spec = PARAKEET_MODELS[model_size]
    root = parakeet_model_dir(model_size, download_root)
    return {
        "encoder": root / spec["encoder"],
        "decoder": root / spec["decoder"],
        "joiner": root / spec["joiner"],
        "tokens": root / spec["tokens"],
    }


def parakeet_model_cached(model_size: str,
                          download_root: str | Path | None = None) -> bool:
    """True when every ONNX/token file for ``model_size`` is already on disk."""
    if not is_parakeet_model(model_size):
        return False
    try:
        paths = _required_model_paths(model_size, download_root)
        return all(p.is_file() and p.stat().st_size > 0 for p in paths.values())
    except Exception:  # noqa: BLE001 — cache check never fails a run
        return False


def _ssl_context() -> ssl.SSLContext:
    try:
        import certifi
        return ssl.create_default_context(cafile=certifi.where())
    except Exception:  # noqa: BLE001
        return ssl.create_default_context()


def _download_guide(model_size: str, target_dir: Path) -> str:
    spec = PARAKEET_MODELS[model_size]
    url = f"{PARAKEET_RELEASE_BASE}/{spec['tarball']}"
    return (
        f"Could not download {model_size!r}. It is a public GitHub release "
        f"(no account or token required):\n"
        f"  1. Check that you are online and have ~1 GB free under {target_dir.parent}\n"
        f"  2. Retry transcription, or download and extract manually:\n"
        f"       {url}\n"
        f"     into:\n"
        f"       {target_dir.parent}\n"
        f"  Once extracted, {model_size} works completely offline."
    )


def ensure_parakeet_model(model_size: str,
                          download_root: str | Path | None = None
                          ) -> dict[str, Path]:
    """Ensure ``model_size`` is downloaded and extracted, returning file paths."""
    if not is_parakeet_model(model_size):
        raise ValueError(f"Unsupported Parakeet model: {model_size!r}")
    paths = _required_model_paths(model_size, download_root)
    if all(p.is_file() and p.stat().st_size > 0 for p in paths.values()):
        return paths

    spec = PARAKEET_MODELS[model_size]
    target_dir = parakeet_model_dir(model_size, download_root)
    base_dir = target_dir.parent
    base_dir.mkdir(parents=True, exist_ok=True)
    url = f"{PARAKEET_RELEASE_BASE}/{spec['tarball']}"
    tmp_tar = base_dir / f".{spec['tarball']}.{uuid.uuid4().hex}.part"

    try:
        logger.info("Downloading %s (~%d MB, first use only) …",
                    model_size, spec["tarball_bytes"] // 1_000_000)
        opener = urllib.request.build_opener(
            urllib.request.HTTPSHandler(context=_ssl_context())
        )
        req = urllib.request.Request(url, headers={"User-Agent": "OffAir"})
        try:
            resp_ctx = opener.open(req, timeout=300)
        except TypeError:
            resp_ctx = opener.open(req)
        with resp_ctx as resp, tmp_tar.open("wb") as out:
            while True:
                chunk = resp.read(1024 * 128)
                if not chunk:
                    break
                out.write(chunk)
    except (urllib.error.URLError, OSError) as exc:
        tmp_tar.unlink(missing_ok=True)
        raise ParakeetModelError(
            f"Failed to download {url}: {exc}\n\n"
            + _download_guide(model_size, target_dir)
        ) from exc

    try:
        verify_artifact(tmp_tar, expected_bytes=spec["tarball_bytes"])
    except ArtifactVerificationError as exc:
        tmp_tar.unlink(missing_ok=True)
        raise ParakeetModelError(
            f"Downloaded {spec['tarball']} failed verification: {exc}\n\n"
            + _download_guide(model_size, target_dir)
        ) from exc

    tmp_extract = Path(tempfile.mkdtemp(
        prefix=f".{spec['dirname']}.", dir=base_dir
    ))
    try:
        logger.info("Extracting %s …", model_size)
        try:
            with tarfile.open(tmp_tar, "r:bz2") as tf:
                tf.extractall(tmp_extract, filter="data")
        except (tarfile.TarError, OSError) as exc:
            raise ParakeetModelError(
                f"Could not extract {spec['tarball']}: {exc}\n\n"
                + _download_guide(model_size, target_dir)
            ) from exc

        extracted_root = tmp_extract / spec["dirname"]
        if not extracted_root.is_dir():
            # Fallback if archive extracted files directly into tmp_extract.
            extracted_root = tmp_extract
        required_names = (
            spec["encoder"], spec["decoder"], spec["joiner"], spec["tokens"]
        )
        missing = [
            fname for fname in required_names
            if not (extracted_root / fname).is_file()
            or (extracted_root / fname).stat().st_size == 0
        ]
        if missing:
            raise ParakeetModelError(
                f"Extracted {spec['tarball']} is missing required files: "
                f"{missing}\n\n" + _download_guide(model_size, target_dir)
            )

        target_dir.mkdir(parents=True, exist_ok=True)
        for fname in required_names:
            shutil.move(str(extracted_root / fname), str(target_dir / fname))
    finally:
        tmp_tar.unlink(missing_ok=True)
        shutil.rmtree(tmp_extract, ignore_errors=True)

    return _required_model_paths(model_size, download_root)


def _decode_audio_16k(audio_input) -> np.ndarray:
    """Coerce a file path or pre-decoded 16 kHz array into 1D float32 samples."""
    if isinstance(audio_input, (str, Path)):
        try:
            from app.transcription.vad import decode_16k_mono
            return decode_16k_mono(audio_input)
        except Exception:  # noqa: BLE001 — fallback to stdlib WAV loader
            from app.diarization.sherpa import _resample_16k
            from app.diarization.simple import load_wav_mono
            samples, rate = load_wav_mono(audio_input)
            return _resample_16k(samples, rate)
    arr = np.asarray(audio_input, dtype=np.float32).reshape(-1)
    return arr


def _join_sp_tokens(tokens: list[str]) -> str:
    """Join SentencePiece / BPE tokens cleanly into readable text."""
    text = "".join(tokens).replace("\u2581", " ")
    # Collapse repeated spaces without touching internal punctuation.
    return " ".join(text.split())


def _segments_from_result(
    text: str,
    tokens: list[str] | None,
    timestamps: list[float] | None,
    *,
    chunk_offset: float,
    chunk_duration: float,
) -> list[SimpleNamespace]:
    """Split a Parakeet chunk recognition result into timestamped segments.

    Uses per-token timestamps emitted by Parakeet TDT so punctuation
    boundaries and >1.2 s pauses become crisp, accurately timed segments
    instead of one monolithic 30-second block.
    """
    cleaned_text = " ".join((text or "").split())
    if not cleaned_text:
        return []

    if (
        not tokens
        or not timestamps
        or len(tokens) != len(timestamps)
    ):
        return [
            SimpleNamespace(
                start=float(chunk_offset),
                end=float(chunk_offset + chunk_duration),
                text=cleaned_text,
            )
        ]

    segments: list[SimpleNamespace] = []
    buf_tokens: list[str] = []
    buf_start: float | None = None
    buf_last_ts: float = 0.0

    def _flush(end_ts: float) -> None:
        nonlocal buf_tokens, buf_start
        if not buf_tokens or buf_start is None:
            buf_tokens = []
            buf_start = None
            return
        seg_text = _join_sp_tokens(buf_tokens)
        if seg_text:
            start_val = max(0.0, float(buf_start))
            end_val = max(start_val + 0.05, min(chunk_duration, float(end_ts)))
            segments.append(
                SimpleNamespace(
                    start=chunk_offset + start_val,
                    end=chunk_offset + end_val,
                    text=seg_text,
                )
            )
        buf_tokens = []
        buf_start = None

    n = len(tokens)
    for idx, (tok, raw_ts) in enumerate(zip(tokens, timestamps)):
        ts = max(0.0, float(raw_ts))
        next_ts = float(timestamps[idx + 1]) if idx + 1 < n else min(
            chunk_duration, ts + 0.35
        )
        is_word_start = (
            tok.startswith("\u2581") or tok.startswith(" ") or not buf_tokens
        )

        # Split BEFORE this token on a long silence gap or long segment at a word start.
        if buf_tokens and buf_start is not None:
            gap = ts - buf_last_ts
            seg_dur = ts - buf_start
            if gap >= PARAKEET_PAUSE_SPLIT_SECONDS:
                _flush(min(chunk_duration, buf_last_ts + 0.35))
            elif is_word_start and seg_dur >= PARAKEET_MAX_SEGMENT_SECONDS:
                _flush(ts)

        if buf_start is None:
            buf_start = ts
        buf_tokens.append(tok)
        buf_last_ts = ts

        # Split AFTER sentence-ending punctuation once we have a reasonable phrase.
        stripped = tok.strip()
        if stripped and stripped[-1] in ".?!":
            current_text = _join_sp_tokens(buf_tokens)
            word_count = len(current_text.split())
            if (
                (ts - buf_start) >= PARAKEET_MIN_SENTENCE_SPLIT_SECONDS
                or word_count >= PARAKEET_MIN_SENTENCE_WORDS
            ):
                _flush(next_ts)

    if buf_tokens and buf_start is not None:
        _flush(min(chunk_duration, max(buf_last_ts + 0.35, buf_start + 0.1)))

    if not segments:
        return [
            SimpleNamespace(
                start=float(chunk_offset),
                end=float(chunk_offset + chunk_duration),
                text=cleaned_text,
            )
        ]
    return segments


class ParakeetModel:
    """sherpa-onnx NeMo Parakeet TDT wrapper compatible with ``WhisperModel``."""

    def __init__(
        self,
        model_size: str = "parakeet-tdt-0.6b-v2",
        *,
        use_gpu: bool = True,
        download_root: str | Path | None = None,
        num_threads: int | None = None,
        recognizer=None,
    ) -> None:
        if not is_parakeet_model(model_size):
            raise ValueError(
                f"Unknown Parakeet model {model_size!r}; supported: "
                f"{sorted(PARAKEET_MODELS)}"
            )
        self.model_size = model_size
        self.use_gpu = bool(use_gpu)
        self.download_root = Path(download_root) if download_root else None
        self.num_threads = (
            int(num_threads)
            if num_threads is not None
            else min(4, max(1, os.cpu_count() or 2))
        )
        self._recognizer = recognizer
        self.provider: str = "cpu"
        self.compute_type: str = "int8"

    def _load_recognizer(self):
        if self._recognizer is not None:
            return self._recognizer
        try:
            import sherpa_onnx
        except ImportError as exc:
            raise RuntimeError(
                "sherpa-onnx is not installed — install it with "
                "`pip install sherpa-onnx`."
            ) from exc

        paths = ensure_parakeet_model(self.model_size, self.download_root)
        provider = sherpa_provider(self.use_gpu)
        log_sherpa_provider(f"Parakeet ({self.model_size})", provider)
        kwargs = {
            "encoder": str(paths["encoder"]),
            "decoder": str(paths["decoder"]),
            "joiner": str(paths["joiner"]),
            "tokens": str(paths["tokens"]),
            "num_threads": self.num_threads,
            "sample_rate": PARAKEET_SAMPLE_RATE,
            "decoding_method": "greedy_search",
            "model_type": "nemo_transducer",
            "provider": provider,
        }
        try:
            self._recognizer = sherpa_onnx.OfflineRecognizer.from_transducer(
                **kwargs
            )
            self.provider = provider
        except Exception as exc:
            if provider == "cpu":
                raise
            logger.warning(
                "Parakeet (%s): provider %r failed (%s) — falling back to CPU",
                self.model_size, provider, exc,
            )
            kwargs["provider"] = "cpu"
            self._recognizer = sherpa_onnx.OfflineRecognizer.from_transducer(
                **kwargs
            )
            self.provider = "cpu"
        return self._recognizer

    def transcribe(
        self,
        audio_input,
        *,
        language: str = "en",
        beam_size: int = 5,
        initial_prompt: str | None = None,
        **_kwargs,
    ) -> tuple[Iterator[SimpleNamespace], SimpleNamespace]:
        """Transcribe a file path or 16 kHz float32 array, yielding segments."""
        del beam_size, initial_prompt  # greedy TDT decoding
        recognizer = self._load_recognizer()
        samples = _decode_audio_16k(audio_input)
        duration = len(samples) / PARAKEET_SAMPLE_RATE
        info = SimpleNamespace(
            language=PARAKEET_MODELS[self.model_size]["language"]
            if language == "en"
            else language,
            duration=duration,
        )

        def _generate() -> Iterator[SimpleNamespace]:
            if samples.size == 0:
                return
            chunk_samples = int(PARAKEET_CHUNK_SECONDS * PARAKEET_SAMPLE_RATE)
            for start_idx in range(0, len(samples), chunk_samples):
                chunk = samples[start_idx:start_idx + chunk_samples]
                if chunk.size == 0:
                    continue
                offset = start_idx / PARAKEET_SAMPLE_RATE
                chunk_dur = chunk.size / PARAKEET_SAMPLE_RATE
                stream = recognizer.create_stream()
                stream.accept_waveform(PARAKEET_SAMPLE_RATE, chunk)
                recognizer.decode_stream(stream)
                res = stream.result
                text = getattr(res, "text", "") or ""
                tokens = list(getattr(res, "tokens", []) or [])
                timestamps = list(getattr(res, "timestamps", []) or [])
                for seg in _segments_from_result(
                    text,
                    tokens,
                    timestamps,
                    chunk_offset=offset,
                    chunk_duration=chunk_dur,
                ):
                    yield seg

        return _generate(), info
