"""Silero VAD gate before faster-whisper (whole-file path only).

Whisper-class models hallucinate closings ("thank you") on
silence, so whole-file transcription first asks a small Silero
VAD model where the speech is and only feeds those regions to
faster-whisper (see :meth:`app.transcription.engine.
TranscriptionEngine.transcribe_file`). Segment timestamps are
mapped back to the original timeline by the engine.

Parameters follow hex's documented starting point: speech
threshold 0.4 (below Silero's 0.5 default, to keep whispers)
and a 160 ms minimum speech duration. Detected regions are
padded conservatively and nearby regions merged, so the gate
never clips real speech to save a little silence.

Fallback semantics — the gate must never make a run worse than
having no gate at all:

- Model absent and the first-use download fails (offline,
  hash mismatch, no onnxruntime): :func:`speech_regions`
  returns ``None`` and the caller transcribes the whole file
  exactly as before. The one exception is digital silence
  (every sample exactly zero), which needs no model to rule
  out and returns ``[]``.
- Audio that cannot be decoded for the VAD pass likewise
  returns ``None`` (whole-file transcription as before).

The model is the official Silero VAD ONNX artifact from
snakers4/silero-vad (MIT), pinned to one upstream commit,
downloaded once on first use into
``~/.offair/models/silero-vad/<commit>/`` and verified by
size + SHA-256 before it is trusted (the tinyfix pattern).
onnxruntime is already a dependency; no new dependency, no
torch, CPU only.
"""
from __future__ import annotations

import hashlib
import logging
import threading
import urllib.request
import uuid
from pathlib import Path

logger = logging.getLogger("offair.transcription.vad")
_VAD_SESSION_LOCK = threading.Lock()
_VAD_SESSION_CACHE: dict[str, object] = {}

#: Upstream commit the pinned artifact was taken from
#: (snakers4/silero-vad master, verified 2026-12-06).
MODEL_COMMIT = "446da2ad95fc90d67a3b12e12ea3f5410b9b3ec4"
MODEL_URL = (
    "https://github.com/snakers4/silero-vad/raw/"
    f"{MODEL_COMMIT}/src/silero_vad/data/silero_vad.onnx")
MODEL_FILE = "silero_vad.onnx"
#: Expected (byte size, SHA-256). The publisher publishes no
#: hash for this file, so this is a locally-pinned hash
#: measured 2026-12-06 from the verified download at
#: MODEL_COMMIT above (the same bytes the master URL served
#: that day). A mismatch means corruption or an upstream
#: change — the download is discarded and the gate falls
#: back to whole-file transcription.
MODEL_BYTES = 2204103
MODEL_SHA256 = (
    "f6f4407b41e05e277e7f5cfd9b9ae957b1dfe763c6076a934734c0b448e09b31")

SAMPLE_RATE = 16000
#: Silero consumes fixed 512-sample (32 ms) windows at 16 kHz,
#: each prefixed with the previous window's last 64 samples.
WINDOW_SAMPLES = 512
CONTEXT_SAMPLES = 64

#: Speech probability at/above which a region opens (hex's
#: starting point; Silero's own default is 0.5).
SPEECH_THRESHOLD = 0.4
#: A region closes once probability falls below this
#: (hysteresis, so a dip mid-word does not split speech).
SILENCE_THRESHOLD = 0.25
#: Regions shorter than this are dropped as blips (hex's
#: 160 ms minimum speech duration).
MIN_SPEECH_SECONDS = 0.16
#: Conservative padding kept around every region so onsets
#: and tails are never clipped.
PAD_SECONDS = 0.30
#: Regions separated by at most this much silence are merged
#: into one transcription pass (context for the decoder;
#: only longer silences are actually skipped).
MERGE_GAP_SECONDS = 1.0


class VadUnavailableError(RuntimeError):
    """The VAD model cannot be loaded (no onnxruntime, no
    network for the first download, or a hash mismatch).
    Callers degrade to whole-file transcription; this is
    never fatal."""


def _model_dir() -> Path:
    return (Path.home() / ".offair" / "models" / "silero-vad"
            / MODEL_COMMIT)


def model_path() -> Path:
    return _model_dir() / MODEL_FILE


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _verified(path: Path) -> bool:
    try:
        return (path.is_file()
                and path.stat().st_size == MODEL_BYTES
                and _sha256(path) == MODEL_SHA256)
    except OSError:
        return False


def ensure_model() -> Path:
    """Path to the verified model, downloading it on first use.

    Raises :class:`VadUnavailableError` when the download
    fails or the bytes do not match the pin.
    """
    path = model_path()
    if _verified(path):
        return path
    path.parent.mkdir(parents=True, exist_ok=True)
    request = urllib.request.Request(
        MODEL_URL, headers={"User-Agent": "OffAir"})
    try:
        import ssl

        import certifi

        context = ssl.create_default_context(cafile=certifi.where())
    except Exception:  # noqa: BLE001 — no certifi: default context;
        # the hash check below is what actually trusts the file.
        context = None
    tmp = path.with_name(f".{path.name}.{uuid.uuid4().hex}.part")
    try:
        logger.info("Downloading Silero VAD model (~2.2 MB, "
                    "first use only) …")
        with urllib.request.urlopen(request, context=context,
                                    timeout=120) as response, open(
                                        tmp, "wb") as handle:
            while True:
                chunk = response.read(1 << 16)
                if not chunk:
                    break
                handle.write(chunk)
    except Exception as exc:  # noqa: BLE001 — any failure degrades
        tmp.unlink(missing_ok=True)
        raise VadUnavailableError(
            f"Silero VAD model download failed: {exc}") from exc
    if not _verified(tmp):
        tmp.unlink(missing_ok=True)
        raise VadUnavailableError(
            "Silero VAD model failed its size/hash check")
    tmp.replace(path)
    return path


def _get_cached_session():
    path_str = str(ensure_model())
    with _VAD_SESSION_LOCK:
        cached = _VAD_SESSION_CACHE.get(path_str)
        if cached is not None:
            return cached
        try:
            import onnxruntime as ort
        except ImportError as exc:
            raise VadUnavailableError(
                "onnxruntime is not installed") from exc
        options = ort.SessionOptions()
        options.intra_op_num_threads = 1
        options.inter_op_num_threads = 1
        session = ort.InferenceSession(
            path_str, sess_options=options,
            providers=["CPUExecutionProvider"])
        _VAD_SESSION_CACHE[path_str] = session
        return session


def decode_16k_mono(audio_path: str | Path):
    """Decode ``audio_path`` to float32 mono samples at 16 kHz.

    Uses faster-whisper's own decoder (PyAV, already a
    dependency) so the VAD hears exactly what the transcriber
    would. Raises on undecodable audio; callers fall back.
    """
    import numpy as np
    from faster_whisper.audio import decode_audio

    samples = decode_audio(str(audio_path), sampling_rate=SAMPLE_RATE)
    return np.asarray(samples, dtype=np.float32).reshape(-1)


def is_digital_silence(samples) -> bool:
    """True when every sample is exactly zero (or there are none).

    Only digital silence may be ruled out without the model —
    quiet-but-real audio always goes through the model or the
    whole-file fallback, never a level check.
    """
    import numpy as np

    return samples.size == 0 or not bool(np.any(samples))


def speech_probabilities(samples, session=None, *,
                         is_cancelled=None) -> list[float]:
    """Per-window (32 ms) speech probabilities for 16 kHz samples.

    ``session`` is an injectable onnxruntime session (tests);
    by default the pinned model is loaded (downloading on
    first use), raising :class:`VadUnavailableError` when it
    cannot be.
    """
    import numpy as np

    if session is None:
        session = _get_cached_session()
    state = np.zeros((2, 1, 128), dtype=np.float32)
    context = np.zeros(CONTEXT_SAMPLES, dtype=np.float32)
    sr_array = np.array(SAMPLE_RATE, dtype=np.int64)
    probabilities: list[float] = []
    for idx, start in enumerate(range(0, len(samples), WINDOW_SAMPLES)):
        if is_cancelled is not None and (idx & 31) == 0 and is_cancelled():
            break
        window = samples[start:start + WINDOW_SAMPLES]
        if len(window) < WINDOW_SAMPLES:
            window = np.pad(window, (0, WINDOW_SAMPLES - len(window)))
        frame = np.concatenate([context, window]).reshape(1, -1)
        output, state = session.run(
            None, {"input": frame, "state": state, "sr": sr_array})
        probabilities.append(float(output[0][0]))
        context = window[-CONTEXT_SAMPLES:]
    return probabilities


def probabilities_to_regions(
        probabilities: list[float], duration_seconds: float, *,
        threshold: float = SPEECH_THRESHOLD,
        silence_threshold: float = SILENCE_THRESHOLD,
        min_speech_seconds: float = MIN_SPEECH_SECONDS,
        pad_seconds: float = PAD_SECONDS,
        merge_gap_seconds: float = MERGE_GAP_SECONDS,
) -> list[tuple[float, float]]:
    """Speech regions (seconds, original timeline) from probabilities.

    A region opens at the first window at/above ``threshold``
    and closes at the first later window below
    ``silence_threshold``; regions shorter than
    ``min_speech_seconds`` are dropped, survivors are padded
    by ``pad_seconds`` on both sides (clamped to the audio)
    and merged across gaps of at most ``merge_gap_seconds``.
    """
    window_seconds = WINDOW_SAMPLES / SAMPLE_RATE
    raw: list[tuple[float, float]] = []
    open_at: float | None = None
    for index, probability in enumerate(probabilities):
        if open_at is None:
            if probability >= threshold:
                open_at = index * window_seconds
        elif probability < silence_threshold:
            raw.append((open_at, index * window_seconds))
            open_at = None
    if open_at is not None:
        raw.append((open_at, len(probabilities) * window_seconds))
    regions: list[tuple[float, float]] = []
    for start, end in raw:
        if end - start < min_speech_seconds:
            continue
        start = max(0.0, start - pad_seconds)
        end = min(duration_seconds, end + pad_seconds)
        if regions and start - regions[-1][1] <= merge_gap_seconds:
            regions[-1] = (regions[-1][0], max(regions[-1][1], end))
        else:
            regions.append((start, end))
    return regions


def speech_regions(audio_path: str | Path,
                   samples=None, *,
                   is_cancelled=None) -> list[tuple[float, float]] | None:
    """Speech regions for ``audio_path``, or ``None`` to fall back.

    ``None`` means "transcribe the whole file exactly as
    before" (model unavailable, undecodable audio, any VAD
    error). ``[]`` means no speech — digital silence, or the
    model found none. ``samples`` may carry pre-decoded 16 kHz
    mono audio so the caller can reuse it for the region
    passes; when omitted the file is decoded here.
    """
    try:
        if samples is None:
            samples = decode_16k_mono(audio_path)
        if is_digital_silence(samples):
            return []
        probabilities = speech_probabilities(
            samples, is_cancelled=is_cancelled)
        if is_cancelled is not None and is_cancelled():
            return []
    except Exception as exc:  # noqa: BLE001 — the gate never breaks a run
        logger.warning("VAD gate unavailable (%s); transcribing "
                       "the whole file.", exc)
        return None
    duration = len(samples) / SAMPLE_RATE
    return probabilities_to_regions(probabilities, duration)
