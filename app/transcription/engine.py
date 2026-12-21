"""Transcription engine — faster-whisper, CPU/int8 by default.

PRD Phase 2. CPU-first: with no NVIDIA GPU (or ``use_gpu`` off) the
model loads on ``"cpu"`` with ``"int8"`` exactly as before; when
CTranslate2 sees a CUDA device and ``use_gpu`` is on, it loads on
the graphics card instead and falls back to CPU — loudly, in the
log — if that fails (see app/compute.py). Model loading is lazy
(nothing is
downloaded or loaded at import time) and :meth:`TranscriptionEngine.unload`
frees the model so a low-RAM machine can reclaim memory between runs.

Whole-file transcription is gated by a Silero VAD model by
default (``vad_enabled``, see :mod:`app.transcription.vad`):
only speech regions are fed to faster-whisper and segment
timestamps are mapped back to the original timeline. While
the VAD model is absent or cannot be fetched, the whole file
is transcribed exactly as before. Near-live chunked
transcription opts out (``use_vad=False``) and is unchanged.

Progress: :meth:`TranscriptionEngine.transcribe_file` calls
``progress_callback(fraction, elapsed_seconds, estimated_remaining_seconds)``
as segments arrive. ``fraction`` is the fraction of the audio duration
transcribed so far (0..1); the remaining-time estimate is
``elapsed / fraction - elapsed`` and is ``None`` until the first segment.
"""
from __future__ import annotations

import gc
import json
import logging
import os
import time
import wave
from dataclasses import dataclass, field
from pathlib import Path
from types import SimpleNamespace
from typing import Callable

from app.config import (
    VAD_DEFAULT_ENABLED,
    WHISPER_COMPUTE_TYPE,
    WHISPER_DEFAULT_MODEL,
    WHISPER_DEVICE,
    WHISPER_MODELS,
    load_settings,
)
from app.compute import mlx_whisper_available, whisper_device
from app.model_artifacts import (
    ArtifactVerificationError,
    verify_artifact,
)
from app.storage.sessions import COMBINED_FILE, MIC_FILE
from app.transcription.parakeet import (
    ParakeetModel,
    is_parakeet_model,
    parakeet_model_cached,
)

logger = logging.getLogger("offair.transcription")

ProgressCallback = Callable[[float, float, float | None], None]

TRANSCRIPT_JSON = "transcript.json"
TRANSCRIPT_TXT = "transcript.txt"
TRANSCRIPT_SRT = "transcript.srt"

# Hugging Face repo IDs used by faster-whisper for each supported size.
_FASTER_WHISPER_HUB_REPOS: dict[str, str] = {
    "tiny": "Systran/faster-whisper-tiny",
    "base": "Systran/faster-whisper-base",
    "small": "Systran/faster-whisper-small",
    "medium": "Systran/faster-whisper-medium",
    "distil-large-v3": "Systran/faster-distil-whisper-large-v3",
    "large-v3-turbo": "mobiuslabsgmbh/faster-whisper-large-v3-turbo",
}

# Optional Apple Silicon MLX Whisper repos (used only when the user
# installs the optional ``mlx-whisper`` package on an M-series Mac).
MLX_WHISPER_REPOS: dict[str, str] = {
    "tiny": "mlx-community/whisper-tiny-mlx",
    "base": "mlx-community/whisper-base-mlx",
    "small": "mlx-community/whisper-small-mlx",
    "medium": "mlx-community/whisper-medium-mlx",
    "distil-large-v3": "mlx-community/distil-whisper-large-v3",
    "large-v3-turbo": "mlx-community/whisper-large-v3-turbo",
}


class _MlxWhisperAdapter:
    """Adapter exposing ``mlx_whisper.transcribe`` with the faster-whisper API."""

    def __init__(self, model_size: str, *, mlx_module=None) -> None:
        if model_size not in MLX_WHISPER_REPOS:
            raise ValueError(f"Unsupported MLX Whisper model: {model_size!r}")
        if mlx_module is None:
            import mlx_whisper  # type: ignore[import-not-found]
            mlx_module = mlx_whisper
        if not callable(getattr(mlx_module, "transcribe", None)):
            raise RuntimeError("mlx_whisper module has no callable transcribe()")
        self.model_size = model_size
        self.repo_id = MLX_WHISPER_REPOS[model_size]
        self._mlx = mlx_module

    def transcribe(
        self,
        audio_input,
        *,
        language: str = "en",
        beam_size: int = 5,
        initial_prompt: str | None = None,
        **_kwargs,
    ):
        del beam_size  # mlx-whisper uses greedy/temperature decoding
        audio_arg = str(audio_input) if isinstance(audio_input, Path) else audio_input
        kwargs: dict = {
            "path_or_hf_repo": self.repo_id,
            "language": language,
        }
        if initial_prompt:
            kwargs["initial_prompt"] = initial_prompt
        out = self._mlx.transcribe(audio_arg, **kwargs) or {}
        raw_segments = out.get("segments") or []

        def _iter_segments():
            for seg in raw_segments:
                text = str(seg.get("text", "")).strip()
                if not text:
                    continue
                yield SimpleNamespace(
                    start=float(seg.get("start", 0.0)),
                    end=float(seg.get("end", 0.0)),
                    text=text,
                )

        info = SimpleNamespace(language=out.get("language", language))
        return _iter_segments(), info


@dataclass
class Segment:
    """One timestamped transcript segment.

    ``speaker`` is None until Phase 3 diarization runs; it is omitted
    from :meth:`to_dict` while None so Phase 2 transcripts are unchanged.
    """

    start: float
    end: float
    text: str
    speaker: str | None = None

    def to_dict(self) -> dict:
        data = {"start": round(self.start, 3), "end": round(self.end, 3),
                "text": self.text}
        if self.speaker is not None:
            data["speaker"] = self.speaker
        return data

    @classmethod
    def from_dict(cls, data: dict) -> "Segment":
        return cls(start=float(data["start"]), end=float(data["end"]),
                   text=str(data["text"]),
                   speaker=data.get("speaker"))


@dataclass
class TranscriptionResult:
    """What a transcription run produced, plus how long it took.

    ``cancelled`` is True when the run stopped early because
    ``is_cancelled`` fired — ``segments`` then holds only the part
    transcribed so far, and :meth:`TranscriptionEngine.
    transcribe_session` writes no files for a cancelled run.
    """

    segments: list[Segment] = field(default_factory=list)
    model: str = WHISPER_DEFAULT_MODEL
    audio_path: Path | None = None
    audio_duration_seconds: float | None = None
    wall_seconds: float = 0.0
    cancelled: bool = False

    @property
    def real_time_factor(self) -> float | None:
        """Wall time / audio duration (<1 means faster than real time)."""
        if not self.audio_duration_seconds:
            return None
        return self.wall_seconds / self.audio_duration_seconds

    @property
    def text(self) -> str:
        return " ".join(s.text for s in self.segments)


def audio_duration_seconds(path: str | Path) -> float | None:
    """Duration of a WAV file in seconds (stdlib only), or None if unknown.

    MP3 / other containers return None — the caller then reports progress
    by segment count instead of by audio time.
    """
    path = Path(path)
    try:
        with wave.open(str(path), "rb") as wav:
            frames = wav.getnframes()
            rate = wav.getframerate()
            return frames / rate if rate else None
    except Exception:
        return None


# Pinned (byte size, SHA-256) for each faster-whisper model's
# ``model.bin``. Publisher-published: Hugging Face serves the LFS
# SHA-256 for each file (checked 2026-12-06 via the Hub API's
# file metadata for Systran/faster-whisper-{tiny,base,small,
# medium}). Only ``model.bin`` has a publisher hash — the other
# files in each repo (config.json, tokenizer.json,
# vocabulary.txt) are regular git files with no LFS hash, so
# they are not pinned here. The download itself is managed by
# faster-whisper via huggingface_hub (OffAir performs no
# download of its own and adds no dependency for this); the
# verification below checks the cached copy before it is
# trusted, the same way the sherpa and MiniLM caches are
# checked. A hash mismatch means the cached copy is corrupt or
# the publisher rotated the file — the guided error tells the
# user to delete the cache folder and retry.
WHISPER_MODEL_BIN_SPECS: dict[str, tuple[int, str]] = {
    "tiny": (75538270,
             "dcb76c6586fc06cbdac6dd21f14cfd129cc4cdd9dce19bf4ffa62e59cbe6e6d1"),
    "base": (145217532,
             "d01c3014881c9c6f3133c182f3d2887eb6ca1c789a7538c5c007196857a0a6a9"),
    "small": (483546902,
              "3e305921506d8872816023e4c273e75d2419fb89b24da97b4fe7bce14170d671"),
    "medium": (1527906378,
               "9b45e1009dcc4ab601eff815b61d80e60ce3fd8c74c1a14f4a282258286b51ae"),
}


def _hub_cache_roots(
        download_root: str | Path | None = None) -> list[Path]:
    """Cache roots faster-whisper (via the Hugging Face hub) uses.

    An explicit ``download_root`` is the only root checked;
    otherwise the hub cache is resolved the way the hub library
    does: ``HF_HUB_CACHE`` (or its alias
    ``HUGGINGFACE_HUB_CACHE``), then ``HF_HOME/hub``, then
    ``XDG_CACHE_HOME/huggingface/hub``, then
    ``~/.cache/huggingface/hub``.
    """
    if download_root:
        return [Path(download_root)]
    roots: list[Path] = []
    hub_cache = (os.environ.get("HF_HUB_CACHE")
                 or os.environ.get("HUGGINGFACE_HUB_CACHE"))
    if hub_cache:
        roots.append(Path(hub_cache))
    hf_home = os.environ.get("HF_HOME")
    if hf_home:
        roots.append(Path(hf_home) / "hub")
    xdg_cache = os.environ.get("XDG_CACHE_HOME")
    if xdg_cache:
        roots.append(Path(xdg_cache) / "huggingface" / "hub")
    roots.append(Path.home() / ".cache" / "huggingface" / "hub")
    return roots


def _hub_repo_cache_dirname(model_size: str) -> str:
    repo = _FASTER_WHISPER_HUB_REPOS.get(
        model_size, f"Systran/faster-whisper-{model_size}"
    )
    return "models--" + repo.replace("/", "--")


def _cached_model_bin_paths(
        model_size: str,
        download_root: str | Path | None = None) -> list[Path]:
    """Every cached ``model.bin`` for ``model_size`` in hub layout.

    Returns [] when nothing is cached. May raise OSError on an
    unreadable cache — callers that must never fail a run use
    :func:`whisper_model_cached` / :func:`verify_cached_whisper_model`
    instead, which fail open.
    """
    name = _hub_repo_cache_dirname(model_size)
    found: list[Path] = []
    seen: set[Path] = set()
    for root in _hub_cache_roots(download_root):
        if root in seen:
            continue
        seen.add(root)
        snapshots = root / name / "snapshots"
        if not snapshots.is_dir():
            continue
        for rev in snapshots.iterdir():
            model_bin = rev / "model.bin"
            if rev.is_dir() and model_bin.is_file():
                found.append(model_bin)
    return found


def verify_cached_whisper_model(
        model_size: str,
        download_root: str | Path | None = None) -> None:
    """Verify the cached faster-whisper ``model.bin`` before use.

    Raises RuntimeError with a guided message when the one
    cached copy fails verification (wrong size/hash, or a
    markup payload). Fails open — returns silently — when
    there is no cached copy, the size has no pin, the cache
    holds more than one snapshot (which revision
    faster-whisper will use cannot be told without the hub
    library, so no single file can be blamed), or the cache
    cannot be read: a cache check must never break a run that
    would otherwise work. Callers verify after the model is
    constructed (construction is what downloads a missing
    model) and before anything is transcribed.
    """
    spec = WHISPER_MODEL_BIN_SPECS.get(model_size)
    if spec is None:
        return
    try:
        candidates = _cached_model_bin_paths(model_size, download_root)
    except Exception:  # noqa: BLE001 — a cache check never fails a run
        logger.warning("Could not inspect the Whisper model cache; "
                       "skipping model.bin verification.")
        return
    if len(candidates) != 1:
        return
    expected_bytes, expected_sha256 = spec
    model_bin = candidates[0]
    try:
        verify_artifact(model_bin, expected_bytes=expected_bytes,
                        expected_sha256=expected_sha256)
    except ArtifactVerificationError as exc:
        raise RuntimeError(
            f"The cached faster-whisper {model_size!r} model failed "
            f"verification: {exc}. The cached copy may be corrupt "
            f"— delete the model cache folder "
            f"({model_bin.parent.parent.parent}) and retry; the "
            f"model will be re-downloaded.") from exc
    except OSError as exc:
        logger.warning("Could not read cached Whisper model %s (%s); "
                       "skipping verification.", model_bin, exc)


def whisper_model_cached(model_size: str,
                         download_root: str | Path | None = None) -> bool:
    """True when the transcription model ``model_size`` is already downloaded.

    Checks the local sherpa-onnx ASR folder for Parakeet TDT models, or
    the Hugging Face hub snapshot cache for faster-whisper models.
    Never raises, never touches the network.
    """
    if is_parakeet_model(model_size):
        return parakeet_model_cached(model_size, download_root)
    try:
        return bool(_cached_model_bin_paths(model_size, download_root))
    except Exception:  # noqa: BLE001 — a cache check never fails a run
        return False


class TranscriptionEngine:
    """Multi-backend local transcription (faster-whisper, Parakeet TDT, MLX).

    CPU-first by default: ``faster-whisper`` runs CPU/int8 (CUDA when
    available and ``use_gpu`` is on, or optional Apple Silicon MLX when
    ``mlx-whisper`` is installed); ``parakeet-tdt-0.6b-v2`` and
    ``parakeet-tdt-0.6b-v3`` run int8 ONNX via ``sherpa-onnx`` (CoreML on
    macOS, DirectML on Windows, CUDA on Linux, CPU fallback everywhere).

    ``model`` is an injectable ``WhisperModel`` (or a fake
    with the same ``transcribe()`` interface) — tests pass a fake so no
    model download or hardware is needed.

    ``vad_enabled`` gates whole-file transcription behind the
    Silero VAD model (:mod:`app.transcription.vad`). ``None``
    (the default) reads the persisted ``vad_enabled`` setting
    for the real model path; with an injected ``model`` it
    defaults to False so fake-model tests never touch the
    VAD download. ``vad_detector`` is an injectable
    ``(audio_path, samples) -> regions | None`` callable
    (tests); ``None`` regions mean "fall back to the whole
    file", ``[]`` means no speech.
    """

    def __init__(self, model_size: str = WHISPER_DEFAULT_MODEL, *,
                 device: str | None = None,
                 compute_type: str | None = None,
                 use_gpu: bool = True,
                 download_root: str | Path | None = None,
                 model=None,
                 vad_enabled: bool | None = None,
                 vad_detector=None) -> None:
        if model_size not in WHISPER_MODELS:
            raise ValueError(
                f"unknown Whisper model {model_size!r}; supported: "
                f"{sorted(WHISPER_MODELS)}")
        if device not in (None, "cpu", "cuda", "coreml", "mlx"):
            raise ValueError(
                f"device must be 'cpu', 'cuda', 'coreml', 'mlx' or None "
                f"(auto), got {device!r}")
        self.model_size = model_size
        # ``device``/``compute_type`` report what actually loaded;
        # until then they hold the CPU defaults (also what an
        # injected test model reports in transcript.json).
        self.device = device or WHISPER_DEVICE
        self.compute_type = compute_type or WHISPER_COMPUTE_TYPE
        self._pinned_device = device
        self._pinned_compute_type = compute_type
        self.use_gpu = bool(use_gpu)
        self.download_root = str(download_root) if download_root else None
        self._model = model  # injected (tests) or None -> lazy-load real one
        if vad_enabled is None:
            if model is not None:
                vad_enabled = False
            else:
                try:
                    vad_enabled = bool(load_settings().vad_enabled)
                except Exception:  # noqa: BLE001 — settings never break init
                    vad_enabled = VAD_DEFAULT_ENABLED
        self.vad_enabled = bool(vad_enabled)
        self._vad_detector = vad_detector

    # ------------------------------------------------------------ model ---
    def _load_faster_whisper(self):
        try:
            from faster_whisper import WhisperModel
        except ImportError as exc:
            raise RuntimeError(
                "faster-whisper is not installed — install it with "
                "`pip install -r requirements.txt`."
            ) from exc
        if self._pinned_device in ("cpu", "cuda"):
            device = self._pinned_device
            compute_type = self._pinned_compute_type or (
                "int8_float16" if device == "cuda"
                else WHISPER_COMPUTE_TYPE)
        elif self.use_gpu:
            device, compute_type = whisper_device(True)
            if self._pinned_compute_type is not None:
                compute_type = self._pinned_compute_type
        else:
            device = WHISPER_DEVICE
            compute_type = (self._pinned_compute_type
                            or WHISPER_COMPUTE_TYPE)
        logger.info("Loading Whisper model %r (%s, %s) …",
                    self.model_size, device, compute_type)
        try:
            model = WhisperModel(
                self.model_size, device=device,
                compute_type=compute_type,
                download_root=self.download_root)
        except Exception as exc:
            if device == "cpu":
                raise
            logger.warning(
                "Whisper model failed to load on the graphics card "
                "(%s, %s: %s) — falling back to CPU",
                device, compute_type, exc)
            device, compute_type = WHISPER_DEVICE, WHISPER_COMPUTE_TYPE
            model = WhisperModel(
                self.model_size, device=device,
                compute_type=compute_type,
                download_root=self.download_root)
        self.device = device
        self.compute_type = compute_type
        logger.info("Whisper model %r running on %s (%s)",
                    self.model_size, device, compute_type)
        # Construction downloads a missing model; verify the
        # cached copy before anything is transcribed with it.
        verify_cached_whisper_model(self.model_size, self.download_root)
        return model

    def _load_model(self):
        if self._model is not None:
            return self._model

        # 1. Parakeet TDT (sherpa-onnx, int8 ONNX, no extra dependencies).
        if is_parakeet_model(self.model_size):
            parakeet_gpu = self.use_gpu and self._pinned_device != "cpu"
            model = ParakeetModel(
                self.model_size,
                use_gpu=parakeet_gpu,
                download_root=self.download_root,
            )
            model._load_recognizer()
            self.device = model.provider
            self.compute_type = model.compute_type
            logger.info("Parakeet model %r running on %s (%s)",
                        self.model_size, self.device, self.compute_type)
            self._model = model
            return self._model

        # 2. Optional Apple Silicon MLX fast path for Whisper models.
        want_mlx = (
            self.model_size in MLX_WHISPER_REPOS
            and (
                self._pinned_device == "mlx"
                or (self._pinned_device is None
                    and self.use_gpu
                    and mlx_whisper_available())
            )
        )
        if want_mlx:
            try:
                model = _MlxWhisperAdapter(self.model_size)
                self.device = "mlx"
                self.compute_type = "float16"
                logger.info(
                    "Whisper model %r running on Apple Silicon MLX (%s)",
                    self.model_size, model.repo_id)
                self._model = model
                return self._model
            except Exception as exc:  # noqa: BLE001
                if self._pinned_device == "mlx":
                    raise
                logger.warning(
                    "Apple Silicon MLX Whisper failed to initialise (%s) — "
                    "falling back to faster-whisper", exc)

        # 3. Standard faster-whisper (CPU int8 or NVIDIA CUDA int8_float16).
        self._model = self._load_faster_whisper()
        return self._model

    def unload(self) -> None:
        """Drop the loaded model and reclaim memory."""
        self._model = None
        gc.collect()

    # ------------------------------------------------------- transcribe ---
    def transcribe_file(self, audio_path: str | Path, *,
                        language: str = "en",
                        initial_prompt: str | None = None,
                        progress_callback: ProgressCallback | None = None,
                        is_cancelled: Callable[[], bool] | None = None,
                        use_vad: bool | None = None
                        ) -> TranscriptionResult:
        """Transcribe one audio file to timestamped segments.

        ``initial_prompt`` is faster-whisper's decode-time context
        (a short string of names/terms that may come up — built from
        the names dictionary by :func:`app.transcription.
        names_dictionary.build_initial_prompt`). It is only passed
        to the model when non-empty, so callers without a dictionary
        behave exactly as before. Raises FileNotFoundError if the
        file does not exist, ValueError for an unsupported model,
        RuntimeError if faster-whisper is missing.

        ``is_cancelled`` is checked before every segment: when it
        fires the run stops and returns the segments transcribed so
        far (``result.cancelled`` is True) instead of raising, so a
        Cancel button is safe and fast. It is also checked before
        the model is loaded and immediately after the load returns:
        a cancel requested while the model is still downloading
        (first run) takes effect as soon as the load finishes — the
        run then unloads the model and returns cancelled without
        transcribing anything. The blocking ``WhisperModel(...)``
        constructor itself cannot be interrupted mid-download, so a
        cancel during a first-run download waits for the load to
        return; the UI says so instead of promising an instant stop.

        ``use_vad`` overrides the engine's ``vad_enabled`` for
        this call: the near-live chunker passes False so
        chunked transcription is unchanged, while whole-file
        calls get the Silero VAD gate (speech regions only,
        timestamps mapped back to the original timeline;
        whole-file fallback while the VAD model is absent).
        """
        audio_path = Path(audio_path)
        if not audio_path.exists():
            raise FileNotFoundError(f"Audio file not found: {audio_path}")
        if is_cancelled is not None and is_cancelled():
            return TranscriptionResult(
                segments=[], model=self.model_size, audio_path=audio_path,
                audio_duration_seconds=audio_duration_seconds(audio_path),
                wall_seconds=0.0, cancelled=True)
        model = self._load_model()
        if is_cancelled is not None and is_cancelled():
            # Cancelled while the model was loading (e.g. during a
            # first-run download): unload and return cancelled
            # without transcribing — no partial work is done.
            self.unload()
            return TranscriptionResult(
                segments=[], model=self.model_size, audio_path=audio_path,
                audio_duration_seconds=audio_duration_seconds(audio_path),
                wall_seconds=0.0, cancelled=True)
        duration = audio_duration_seconds(audio_path)

        started = time.monotonic()
        segments: list[Segment] = []
        cancelled = False
        transcribe_kwargs: dict = {"language": language, "beam_size": 5}
        if initial_prompt:
            transcribe_kwargs["initial_prompt"] = initial_prompt
        # Passes to run: (audio input, offset into the original
        # timeline). Without the VAD gate — or when it falls
        # back — this is the single whole-file pass, exactly
        # as before. With the gate it is one pass per speech
        # region over the decoded 16 kHz samples; segment
        # timestamps get the region offset added back.
        passes: list[tuple[object, float]] = [(str(audio_path), 0.0)]
        if self.vad_enabled if use_vad is None else use_vad:
            gated = self._vad_passes(audio_path, is_cancelled=is_cancelled)
            if gated is not None:
                passes = gated
            if is_cancelled is not None and is_cancelled():
                cancelled = True
                passes = []
        for pass_index, (audio_input, offset) in enumerate(passes):
            if cancelled:
                break
            # Between region passes (not before the first: the
            # pre/post-load checks above already ran).
            if (pass_index and is_cancelled is not None
                    and is_cancelled()):
                cancelled = True
                break
            # faster-whisper returns (generator-of-segments, info);
            # iterating the generator does the work, so progress
            # is reported per segment.
            try:
                raw_segments, _info = model.transcribe(
                    audio_input, **transcribe_kwargs)
            except Exception as exc:
                if (isinstance(model, _MlxWhisperAdapter)
                        and self._pinned_device != "mlx"):
                    logger.warning(
                        "Apple Silicon MLX Whisper failed during "
                        "transcription (%s) — falling back to faster-whisper",
                        exc)
                    model = self._load_faster_whisper()
                    self._model = model
                    raw_segments, _info = model.transcribe(
                        audio_input, **transcribe_kwargs)
                else:
                    raise
            for raw in raw_segments:
                if is_cancelled is not None and is_cancelled():
                    cancelled = True
                    break
                segments.append(Segment(
                    start=float(raw.start) + offset,
                    end=float(raw.end) + offset,
                    text=str(raw.text).strip()))
                if progress_callback is not None and duration:
                    fraction = min(1.0, segments[-1].end / duration)
                    elapsed = time.monotonic() - started
                    remaining = (elapsed / fraction - elapsed
                                 if fraction > 0 else None)
                    progress_callback(fraction, elapsed, remaining)
        wall = time.monotonic() - started
        if not cancelled and progress_callback is not None:
            progress_callback(1.0, wall, 0.0)
        result = TranscriptionResult(
            segments=segments, model=self.model_size,
            audio_path=audio_path, audio_duration_seconds=duration,
            wall_seconds=wall, cancelled=cancelled)
        logger.info("Transcribed %s: %d segments in %.1fs (RTF %.2f)%s",
                    audio_path.name, len(segments), wall,
                    result.real_time_factor or 0,
                    " — cancelled" if cancelled else "")
        return result

    def _vad_passes(self, audio_path: Path, *, is_cancelled=None):
        """Speech-region passes for the VAD gate, or ``None``.

        ``None`` means fall back to the whole-file pass
        (undecodable audio, VAD model absent/unavailable, any
        gate error). An empty list means no speech — nothing
        is transcribed. Otherwise one ``(samples, offset)``
        pass per speech region.
        """
        from app.transcription import vad

        try:
            samples = vad.decode_16k_mono(audio_path)
        except Exception as exc:  # noqa: BLE001 — gate never breaks a run
            logger.warning("VAD gate could not decode %s (%s); "
                           "transcribing the whole file.",
                           audio_path.name, exc)
            return None
        detector = self._vad_detector or vad.speech_regions
        try:
            if self._vad_detector is None:
                regions = vad.speech_regions(
                    audio_path, samples, is_cancelled=is_cancelled)
            else:
                regions = detector(audio_path, samples)
        except Exception as exc:  # noqa: BLE001 — gate never breaks a run
            logger.warning("VAD gate failed (%s); transcribing "
                           "the whole file.", exc)
            return None
        if regions is None:
            return None
        logger.info("VAD gate: %d speech region(s) in %s",
                    len(regions), audio_path.name)
        return [(samples[int(start * vad.SAMPLE_RATE):
                         int(end * vad.SAMPLE_RATE)], float(start))
                for start, end in regions]

    def write_transcript_files(
            self, session_dir: str | Path,
            result: TranscriptionResult, *, language: str = "en") -> dict:
        """Write ``transcript.json`` / ``.txt`` / ``.srt`` for ``result``.

        The single writer for a canonical transcript — used both by
        :meth:`transcribe_session` (full-file path) and by the
        live + tail finalize, which builds its ``result`` from the
        chunker's merged segments instead of a single pass. Returns
        the ``transcript.json`` payload. Does not load the model.
        """
        from app.transcription.exports import export_srt, export_txt

        session_dir = Path(session_dir)
        audio_path = result.audio_path
        payload = {
            "model": result.model,
            "device": self.device,
            "compute_type": self.compute_type,
            "language": language,
            "audio_file": audio_path.name if audio_path is not None else None,
            "audio_duration_seconds": result.audio_duration_seconds,
            "wall_seconds": round(result.wall_seconds, 2),
            "real_time_factor": (round(result.real_time_factor, 3)
                                 if result.real_time_factor is not None
                                 else None),
            "segments": [s.to_dict() for s in result.segments],
        }
        (session_dir / TRANSCRIPT_JSON).write_text(
            json.dumps(payload, indent=2), encoding="utf-8")
        export_txt(result.segments, session_dir / TRANSCRIPT_TXT)
        export_srt(result.segments, session_dir / TRANSCRIPT_SRT)
        logger.info("Wrote %s (+ .txt/.srt) in %s",
                    TRANSCRIPT_JSON, session_dir)
        return payload

    def transcribe_session(self, session_dir: str | Path, *,
                           language: str = "en",
                           initial_prompt: str | None = None,
                           progress_callback: ProgressCallback | None = None,
                           is_cancelled: Callable[[], bool] | None = None
                           ) -> TranscriptionResult:
        """Transcribe a Phase 1 session folder.

        Uses ``combined.wav`` if present, else ``mic.wav``. Writes
        ``transcript.json`` (segments + run metadata), ``transcript.txt``
        and ``transcript.srt`` next to the WAVs, and returns the result.
        ``initial_prompt`` is forwarded to :meth:`transcribe_file`
        (names-dictionary biasing — see :mod:`app.transcription.
        names_dictionary`).

        A cancelled run (``is_cancelled`` fired) returns the partial
        segments with ``result.cancelled`` True and writes NO files —
        a cancelled manual transcription never leaves a partial
        ``transcript.json`` behind.
        """
        session_dir = Path(session_dir)
        audio_path = session_dir / COMBINED_FILE
        if not audio_path.exists():
            audio_path = session_dir / MIC_FILE
        if not audio_path.exists():
            raise FileNotFoundError(
                f"No {COMBINED_FILE} or {MIC_FILE} in {session_dir}")
        result = self.transcribe_file(
            audio_path, language=language, initial_prompt=initial_prompt,
            progress_callback=progress_callback,
            is_cancelled=is_cancelled)
        if result.cancelled:
            return result
        self.write_transcript_files(session_dir, result,
                                    language=language)
        return result
