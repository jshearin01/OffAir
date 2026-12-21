"""Multi-speaker diarization via sherpa-onnx — no token, CPU-first.

This is the third diarization mode (after ``simple`` and ``full`` /
pyannote). It runs ``sherpa_onnx.OfflineSpeakerDiarization``: the
pyannote segmentation model exported to ONNX, plus 3D-Speaker
ERes2Net speaker embeddings, plus threshold-based clustering.

Why this mode exists: it is the only full diarization path that has
actually run on this VM (Nov 8 2026 tryouts, see TRYOUTS.md) —
pyannote needs a Hugging Face account, accepted licences and a
token, and torch never installed here; sherpa needs none of that.
Its models come from public GitHub releases (no account, no token,
no login) and are downloaded once on first use into
``~/.offair/models/sherpa-diarization/``; after that it works
fully offline.

Models (ONNX; CPU by default, graphics card when a sherpa GPU build is installed — see app/compute.py):

* Segmentation: ``sherpa-onnx-pyannote-segmentation-3-0.tar.bz2``
  (7.0 MB tarball; ``model.onnx`` 6.0 MB inside) — the pyannote
  segmentation-3.0 weights exported to ONNX by the sherpa-onnx
  project. The weights are pyannote-derived, but the ONNX export
  is hosted on GitHub releases and needs no Hugging Face account.
* Embeddings: ``3dspeaker_speech_eres2net_sv_en_voxceleb_16k.onnx``
  (26.5 MB) — 3D-Speaker ERes2Net, 192-dim, Apache 2.0.

Measured on the fixture (Nov 8 2026, 61.3 s, 3 TTS voices, 9
turns — see ``docs/CPU_TIMES.md``): 9/9 turns correct, RTF ~0.35,
peak RSS ~262 MB.

Clustering — threshold, not a fixed count: the tryout hardcoded
``num_clusters=3`` because the fixture's speaker count was known.
Production code must not do that, so the default is
``FastClusteringConfig(num_clusters=-1, threshold=0.5)``: clusters
merge while their cosine similarity is above the threshold, and
the speaker count is discovered from the audio. An optional
``expected_speakers`` hint (1–10, 0 = auto) pins the cluster
count instead, for meetings where the count is known.

Threshold choice (documented, measured): on the fixture,
ERes2Net same-speaker cosine is 0.82–0.89 and cross-speaker
cosine is ~0.0–0.02 (margin 0.810 — the best of everything
tested, see TRYOUTS.md). 0.5 sits midway between those bands.
Thresholds 0.5, 0.6 and 0.7 were all run against the fixture and
all produced the same 9 segments, 3 speakers, 9/9 identity, so
the result is not knife-edge sensitive to the exact value; 0.5
is sherpa-onnx's own default and the value shipped here.
Re-measure on real meeting audio before trusting it blindly —
noisy rooms and short turns will narrow the margin.

Lazy import: importing this module never imports sherpa-onnx.
``SherpaDiarizer`` loads it (and the models) on first use, so
importing OffAir, running simple mode, and running the unit
tests all work on a machine without sherpa-onnx installed.

Output shape: :meth:`SherpaDiarizer.diarize` returns a
:class:`SherpaDiarizationResult` whose :meth:`to_dict` has the
same keys as the pyannote full mode (``mode`` / ``method`` /
``model`` / ``turns`` / ``speakers`` / ``wall_seconds``), with
generic ``SPEAKER_00`` labels — renames are the Speaker Name
Panel's job (``app.diarization.names``), exactly as for full
mode. One difference from raw sherpa output: cluster ids are
renumbered to contiguous ``SPEAKER_00``/``01``… in order of
first appearance, because threshold clustering can leave gaps
(e.g. speakers 00, 01, 03 with no 02).
"""
from __future__ import annotations

import logging
import shutil
import ssl
import tarfile
import tempfile
import time
import urllib.error
import urllib.request
import uuid
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from app.compute import log_sherpa_provider, sherpa_provider
from app.diarization.simple import load_wav_mono
from app.model_artifacts import (
    ArtifactVerificationError,
    artifact_is_valid,
    install_verified,
)

logger = logging.getLogger("offair.diarization.sherpa")

# --- Models ---------------------------------------------------------------
# GitHub release tags (note: sherpa-onnx's own tag really is spelled
# "speaker-recongition-models" — that is their typo, not ours).
SHERPA_RELEASE_BASE = (
    "https://github.com/k2-fsa/sherpa-onnx/releases/download")
SEGMENTATION_RELEASE_TAG = "speaker-segmentation-models"
SEGMENTATION_TARBALL = "sherpa-onnx-pyannote-segmentation-3-0.tar.bz2"
SEGMENTATION_MODEL_FILE = "model.onnx"  # inside the extracted tarball dir
SEGMENTATION_TARBALL_BYTES = 6958444
SEGMENTATION_MODEL_BYTES = 5992913
# SHA-256 pins for the sherpa artifacts. The publisher (k2-fsa /
# sherpa-onnx) publishes NO hash for these release files — the
# release pages carry no checksum — so these are pinned from a
# verified download already on this machine (measured 2026-12-06
# from ~/.offair/models/, sizes matching the constants above),
# NOT publisher-published. The tarball hash is corroborated by an
# independent third-party pin of the same file, but it is still
# recorded here as locally pinned, not publisher-published. If
# the release files ever change, the size check fails first and
# this comment says where the new pin must come from. The
# extracted model.onnx is verified separately after extraction:
# a tarball with the right hash cannot smuggle in a different
# model, and a bad extraction is caught too.
SEGMENTATION_TARBALL_SHA256 = (
    "24615ee884c897d9d2ba09bb4d30da6bb1b15e685065962db5b02e76e4996488")
SEGMENTATION_MODEL_SHA256 = (
    "220ad67ca923bef2fa91f2390c786097bf305bceb5e261d4af67b38e938e1079")
EMBEDDING_MODEL_FILE = "3dspeaker_speech_eres2net_sv_en_voxceleb_16k.onnx"
EMBEDDING_MODEL_BYTES = 26485263
EMBEDDING_MODEL_SHA256 = (
    "c59158379255ad66e161679cca6af8d52d51e389e3224ab7d7a7baae295c2db5")
EMBEDDING_RELEASE_TAG = "speaker-recongition-models"
# 3D-Speaker ERes2Net models are Apache 2.0 (see TRYOUTS.md).
EMBEDDING_MODEL_LICENSE = "Apache-2.0"

SHERPA_DEFAULT_MODEL_DIR: Path = (
    Path.home() / ".offair" / "models" / "sherpa-diarization")

# Clustering defaults — see the module docstring for how 0.5 was picked.
SHERPA_DEFAULT_CLUSTERING_THRESHOLD: float = 0.5
SHERPA_MIN_CLUSTERING_THRESHOLD: float = 0.05
SHERPA_MAX_CLUSTERING_THRESHOLD: float = 0.95
# 0 = auto (threshold clustering); 1–10 pins the cluster count.
SHERPA_DEFAULT_EXPECTED_SPEAKERS: int = 0
SHERPA_MIN_EXPECTED_SPEAKERS: int = 1
SHERPA_MAX_EXPECTED_SPEAKERS: int = 10

SHERPA_SAMPLE_RATE: int = 16000  # both models expect 16 kHz
SHERPA_NUM_THREADS: int = 2
SHERPA_MIN_DURATION_ON: float = 0.3
SHERPA_MIN_DURATION_OFF: float = 0.5

MODE_NAME = "sherpa"
MODE_LABEL = "Sherpa — multi-speaker (no token, CPU) (default)"
MODE_METHOD = ("sherpa-onnx (pyannote segmentation ONNX + "
               "ERes2Net embeddings, threshold clustering)")


class SherpaNotInstalledError(RuntimeError):
    """Raised when sherpa-onnx is not installed."""


class SherpaModelError(RuntimeError):
    """Raised when the sherpa models cannot be obtained.

    The message is always a guided one: what to check (network,
    disk space) and that no account or token is needed — the
    models are public GitHub releases.
    """


def sherpa_install_guide() -> str:
    """How to install sherpa-onnx (shown when it is missing)."""
    return (
        "sherpa-onnx is not installed. It is a small CPU-only install "
        "(no torch, no GPU):\n"
        "    pip install sherpa-onnx\n"
        "The diarization models (~33 MB) download once on first use "
        "from public GitHub releases — no account, no token, no login. "
        "Simple mode keeps working without it."
    )


def model_download_guide() -> str:
    """Guided error text for a failed model download."""
    return (
        "Could not download the sherpa diarization models. They are "
        "public files on GitHub releases — no account, no token and "
        "no login are needed — so this is a network or disk problem, "
        "not a permissions problem:\n"
        "  1. Check the machine is online, then retry diarization.\n"
        "  2. Check there is ~50 MB free under "
        f"{SHERPA_DEFAULT_MODEL_DIR}\n"
        "  3. Or download the two files by hand into that folder:\n"
        f"       {SEGMENTATION_TARBALL}\n"
        f"       {EMBEDDING_MODEL_FILE}\n"
        "     from:\n"
        f"       {SHERPA_RELEASE_BASE}/{SEGMENTATION_RELEASE_TAG}/\n"
        f"       {SHERPA_RELEASE_BASE}/{EMBEDDING_RELEASE_TAG}/\n"
        "  Once the files are in place, diarization works fully offline."
    )


def sherpa_importable() -> bool:
    """Best-effort probe: sherpa_onnx imports cleanly.

    Never raises — availability checks must not crash the app if
    an optional dependency is half-installed. The strict error
    lives in :meth:`SherpaDiarizer._load`.
    """
    try:
        import sherpa_onnx  # noqa: F401
    except Exception:  # noqa: BLE001 — any import failure means "no"
        return False
    return True


def validate_sherpa_settings(expected_speakers: int | None,
                             clustering_threshold: float | None
                             ) -> tuple[int, float]:
    """Validate the sherpa clustering settings.

    ``expected_speakers``: 0 or None = auto (threshold clustering);
    otherwise an integer 1–10. ``clustering_threshold``: a float
    strictly between 0 and 1 (the cosine-similarity merge
    threshold). Returns ``(expected_speakers, threshold)`` with
    defaults filled in. Raises ValueError on a bad value.
    """
    if expected_speakers is None:
        expected_speakers = SHERPA_DEFAULT_EXPECTED_SPEAKERS
    if isinstance(expected_speakers, bool) \
            or not isinstance(expected_speakers, int):
        raise ValueError(
            f"expected_speakers must be an integer, got "
            f"{expected_speakers!r}")
    if expected_speakers != 0 and not (
            SHERPA_MIN_EXPECTED_SPEAKERS <= expected_speakers
            <= SHERPA_MAX_EXPECTED_SPEAKERS):
        raise ValueError(
            f"expected_speakers must be 0 (auto) or between "
            f"{SHERPA_MIN_EXPECTED_SPEAKERS} and "
            f"{SHERPA_MAX_EXPECTED_SPEAKERS}, got {expected_speakers}")
    if clustering_threshold is None:
        clustering_threshold = SHERPA_DEFAULT_CLUSTERING_THRESHOLD
    if isinstance(clustering_threshold, bool) or not isinstance(
            clustering_threshold, (int, float)):
        raise ValueError(
            f"clustering_threshold must be a number, got "
            f"{clustering_threshold!r}")
    clustering_threshold = float(clustering_threshold)
    if not (SHERPA_MIN_CLUSTERING_THRESHOLD <= clustering_threshold
            <= SHERPA_MAX_CLUSTERING_THRESHOLD):
        raise ValueError(
            f"clustering_threshold must be between "
            f"{SHERPA_MIN_CLUSTERING_THRESHOLD} and "
            f"{SHERPA_MAX_CLUSTERING_THRESHOLD}, got "
            f"{clustering_threshold}")
    return expected_speakers, clustering_threshold


def _ssl_context() -> ssl.SSLContext:
    """SSL context for model downloads.

    Uses certifi's CA bundle when it is installed (it is a transitive
    dependency via huggingface_hub/requests, and PyInstaller collects
    it into the frozen app). This matters on machines whose system
    cert store is stale or incomplete — e.g. a bare Windows eval
    install, where urllib's default verification fails for
    github.com's chain with CERTIFICATE_VERIFY_FAILED ("unable to get
    local issuer certificate") while the certifi bundle verifies
    fine (verified Nov 9 2026 on the Windows VM). Falls back to the
    default context when certifi is absent.
    """
    try:
        import certifi

        return ssl.create_default_context(cafile=certifi.where())
    except Exception:  # noqa: BLE001 — fall back to the default context
        return ssl.create_default_context()


def _download(url: str, dest: Path, expected_bytes: int | None = None,
              expected_sha256: str | None = None,
              progress_callback=None) -> None:
    """Download ``url`` to ``dest`` (staged: temp file + verify + rename).

    The download goes to a ``.part`` temp file, which is verified
    (size + SHA-256 + markup sniff) before it replaces ``dest``,
    so a corrupt, truncated, or block-page download never
    overwrites a previous good copy, and a failed download leaves
    no partial file behind.

    Raises :class:`SherpaModelError` with the guided message on
    any network failure, and on a size/hash/markup mismatch when
    the expected value is known.
    """
    tmp = dest.with_name(f".{dest.name}.{uuid.uuid4().hex}.part")
    try:
        opener = urllib.request.build_opener(
            urllib.request.HTTPSHandler(context=_ssl_context()))
        try:
            resp_ctx = opener.open(url, timeout=120)
        except TypeError:
            resp_ctx = opener.open(url)
        with resp_ctx as resp, tmp.open("wb") as out:
            total = int(resp.headers.get("Content-Length") or 0)
            done = 0
            while True:
                chunk = resp.read(1024 * 64)
                if not chunk:
                    break
                out.write(chunk)
                done += len(chunk)
                if progress_callback is not None and total > 0:
                    progress_callback(
                        min(1.0, done / total),
                        f"Downloading {dest.name}…")
    except (urllib.error.URLError, OSError) as exc:
        tmp.unlink(missing_ok=True)
        raise SherpaModelError(
            f"Failed to download {url}: {exc}\n\n"
            + model_download_guide()) from exc
    try:
        install_verified(tmp, dest, expected_bytes=expected_bytes,
                         expected_sha256=expected_sha256)
    except ArtifactVerificationError as exc:
        raise SherpaModelError(
            f"Downloaded {dest.name} failed verification: {exc} — "
            f"the download may be incomplete, corrupt, or a proxy "
            f"block page, or the release may have changed.\n\n"
            + model_download_guide()) from exc


def _extract_segmentation_model(tarball: Path, model_dir: Path) -> Path:
    """Extract ``model.onnx`` from ``tarball`` into ``model_dir``.

    Extraction goes to a temp directory; the extracted model is
    verified (size + SHA-256 + markup sniff) there, and only
    then does it replace the installed ``model.onnx`` — a bad
    extraction never overwrites a previous good copy. Only the
    model file is replaced; the tarball's other files (README,
    scripts) are left as they were.
    """
    seg_dir = model_dir / "sherpa-onnx-pyannote-segmentation-3-0"
    tmp_dir = Path(tempfile.mkdtemp(
        prefix=".sherpa-onnx-pyannote-segmentation-3-0.",
        dir=model_dir))
    try:
        try:
            with tarfile.open(tarball, "r:bz2") as tf:
                # filter="data": only regular files/dirs, no
                # absolute paths or device nodes (also silences
                # the Python 3.14 extraction-filter warning).
                tf.extractall(tmp_dir, filter="data")
        except (tarfile.TarError, OSError) as exc:
            raise SherpaModelError(
                f"Could not extract {tarball}: {exc}\n\n"
                + model_download_guide()) from exc
        extracted = tmp_dir / seg_dir.name / SEGMENTATION_MODEL_FILE
        if not extracted.exists():
            raise SherpaModelError(
                f"Downloaded {SEGMENTATION_TARBALL} but it did not "
                f"contain {SEGMENTATION_MODEL_FILE} where expected.\n\n"
                + model_download_guide())
        try:
            seg_dir.mkdir(parents=True, exist_ok=True)
            install_verified(extracted, seg_dir / SEGMENTATION_MODEL_FILE,
                             expected_bytes=SEGMENTATION_MODEL_BYTES,
                             expected_sha256=SEGMENTATION_MODEL_SHA256)
        except ArtifactVerificationError as exc:
            raise SherpaModelError(
                f"Extracted {SEGMENTATION_MODEL_FILE} failed "
                f"verification: {exc} — the tarball contents may "
                f"have changed.\n\n"
                + model_download_guide()) from exc
    finally:
        shutil.rmtree(tmp_dir, ignore_errors=True)
    return seg_dir / SEGMENTATION_MODEL_FILE


def ensure_sherpa_models(model_dir: str | Path | None = None,
                         progress_callback=None
                         ) -> tuple[Path, Path]:
    """Return ``(segmentation_model_path, embedding_model_path)``.

    Downloads any missing model into ``model_dir`` (default
    ``~/.offair/models/sherpa-diarization/``) from the public
    GitHub releases — no token, no login. A file already present
    and passing verification (exact size + pinned SHA-256 + no
    markup) is reused and never re-downloaded; a present file
    that fails verification is discarded and re-downloaded, so
    a corrupt or block-page cache is never trusted. The
    segmentation tarball is extracted in place; the extracted
    ``model.onnx`` is verified before it replaces any previous
    copy.

    Raises :class:`SherpaModelError` (guided message) when a
    download fails — e.g. the machine is offline on first use.
    """
    model_dir = Path(model_dir) if model_dir is not None \
        else SHERPA_DEFAULT_MODEL_DIR
    model_dir.mkdir(parents=True, exist_ok=True)
    seg_dir = model_dir / "sherpa-onnx-pyannote-segmentation-3-0"
    seg_model = seg_dir / SEGMENTATION_MODEL_FILE
    emb_model = model_dir / EMBEDDING_MODEL_FILE

    if not artifact_is_valid(emb_model,
                             expected_bytes=EMBEDDING_MODEL_BYTES,
                             expected_sha256=EMBEDDING_MODEL_SHA256):
        emb_model.unlink(missing_ok=True)
        logger.info("Downloading sherpa ERes2Net model (%s MB) …",
                    EMBEDDING_MODEL_BYTES // 1_000_000)
        _download(
            f"{SHERPA_RELEASE_BASE}/{EMBEDDING_RELEASE_TAG}/"
            f"{EMBEDDING_MODEL_FILE}",
            emb_model, expected_bytes=EMBEDDING_MODEL_BYTES,
            expected_sha256=EMBEDDING_MODEL_SHA256,
            progress_callback=progress_callback)
    if not artifact_is_valid(seg_model,
                             expected_bytes=SEGMENTATION_MODEL_BYTES,
                             expected_sha256=SEGMENTATION_MODEL_SHA256):
        tarball = model_dir / SEGMENTATION_TARBALL
        if not artifact_is_valid(tarball,
                                 expected_bytes=SEGMENTATION_TARBALL_BYTES,
                                 expected_sha256=SEGMENTATION_TARBALL_SHA256):
            tarball.unlink(missing_ok=True)
            logger.info("Downloading sherpa segmentation model (%s MB) …",
                        SEGMENTATION_TARBALL_BYTES // 1_000_000)
            _download(
                f"{SHERPA_RELEASE_BASE}/{SEGMENTATION_RELEASE_TAG}/"
                f"{SEGMENTATION_TARBALL}",
                tarball, expected_bytes=SEGMENTATION_TARBALL_BYTES,
                expected_sha256=SEGMENTATION_TARBALL_SHA256,
                progress_callback=progress_callback)
        logger.info("Extracting segmentation model …")
        seg_model = _extract_segmentation_model(tarball, model_dir)
    return seg_model, emb_model


def check_availability(model_dir: str | Path | None = None) -> dict:
    """Availability info for the mode picker (UI calls this).

    Returns ``{"installed": bool, "models_present": bool,
    "model_dir": str, "label": str, "ready": bool}``. ``ready``
    means diarization can run right now (installed + models
    present); otherwise the first run downloads the models.
    Never raises and never downloads anything.
    """
    model_dir = Path(model_dir) if model_dir is not None \
        else SHERPA_DEFAULT_MODEL_DIR
    seg = (model_dir / "sherpa-onnx-pyannote-segmentation-3-0"
           / SEGMENTATION_MODEL_FILE)
    emb = model_dir / EMBEDDING_MODEL_FILE
    models_present = (
        artifact_is_valid(seg, expected_bytes=SEGMENTATION_MODEL_BYTES,
                          expected_sha256=SEGMENTATION_MODEL_SHA256)
        and artifact_is_valid(emb, expected_bytes=EMBEDDING_MODEL_BYTES,
                              expected_sha256=EMBEDDING_MODEL_SHA256))
    installed = sherpa_importable()
    return {"installed": installed, "models_present": models_present,
            "model_dir": str(model_dir), "label": MODE_LABEL,
            "ready": installed and models_present}


def _resample_16k(samples: np.ndarray, sample_rate: int) -> np.ndarray:
    """Resample mono audio to 16 kHz (chunked linear interpolation).

    The sherpa segmentation + embedding models expect 16 kHz.
    Chunked float32 interpolation keeps memory bounded even on
    hour-long 48 kHz recordings.
    """
    n_in = len(samples)
    if n_in == 0 or sample_rate <= 0:
        return np.zeros(0, dtype=np.float32)
    if sample_rate == SHERPA_SAMPLE_RATE:
        return np.asarray(samples, dtype=np.float32)
    n_out = int(n_in * SHERPA_SAMPLE_RATE / sample_rate)
    if n_out <= 0:
        return np.zeros(0, dtype=np.float32)
    if n_out == 1:
        return np.array([float(samples[0])], dtype=np.float32)
    out = np.empty(n_out, dtype=np.float32)
    scale = (n_in - 1) / (n_out - 1)
    chunk_size = 65536
    for start in range(0, n_out, chunk_size):
        end = min(n_out, start + chunk_size)
        pos = np.arange(start, end, dtype=np.float64) * scale
        lo = np.floor(pos).astype(np.int64)
        hi = np.minimum(lo + 1, n_in - 1)
        frac = (pos - lo).astype(np.float32)
        out[start:end] = (samples[lo].astype(np.float32) * (1.0 - frac)
                          + samples[hi].astype(np.float32) * frac)
    return out


# VAD gating constants for skipping long stretches of silence before
# pyannote segmentation ONNX runs. Only compact when at least 15% of the
# recording is silence; insert a tiny 0.25 s zero-filled buffer between
# non-adjacent speech regions so adjacent speakers across a skipped gap
# get a clean acoustic boundary.
SHERPA_VAD_MIN_SILENCE_RATIO: float = 0.15
SHERPA_VAD_GAP_FILL_SECONDS: float = 0.25
SHERPA_VAD_MIN_MAPPED_TURN_SECONDS: float = 0.05


def _compact_speech_audio(
    audio16k: np.ndarray,
    regions: list[tuple[float, float]],
    *,
    sample_rate: int = SHERPA_SAMPLE_RATE,
    gap_seconds: float = SHERPA_VAD_GAP_FILL_SECONDS,
) -> tuple[np.ndarray, list[tuple[float, float, float, float]]]:
    """Concatenate speech regions with tiny silence separators.

    Returns ``(compact_audio, intervals)`` where each entry in
    ``intervals`` is ``(compact_start, compact_end, orig_start, orig_end)``
    in seconds.
    """
    n_total = len(audio16k)
    if n_total == 0 or not regions:
        return np.zeros(0, dtype=np.float32), []

    # Normalise, clamp, and merge any overlapping/adjacent regions.
    cleaned: list[tuple[int, int]] = []
    for start_s, end_s in sorted(regions):
        i0 = max(0, min(n_total, int(round(start_s * sample_rate))))
        i1 = max(0, min(n_total, int(round(end_s * sample_rate))))
        if i1 <= i0:
            continue
        if cleaned and i0 <= cleaned[-1][1]:
            cleaned[-1] = (cleaned[-1][0], max(cleaned[-1][1], i1))
        else:
            cleaned.append((i0, i1))

    if not cleaned:
        return np.zeros(0, dtype=np.float32), []

    gap_samples = max(0, int(round(gap_seconds * sample_rate)))
    gap_buf = np.zeros(gap_samples, dtype=np.float32) if gap_samples else None

    parts: list[np.ndarray] = []
    intervals: list[tuple[float, float, float, float]] = []
    cursor = 0
    for idx, (i0, i1) in enumerate(cleaned):
        if idx > 0 and gap_buf is not None:
            parts.append(gap_buf)
            cursor += gap_samples
        piece = audio16k[i0:i1]
        parts.append(piece)
        c_start = cursor / sample_rate
        cursor += len(piece)
        c_end = cursor / sample_rate
        intervals.append((c_start, c_end, i0 / sample_rate, i1 / sample_rate))

    return np.concatenate(parts).astype(np.float32, copy=False), intervals


def _remap_turns_from_compact(
    raw_turns: list[tuple[float, float, int]],
    intervals: list[tuple[float, float, float, float]],
    *,
    min_turn_seconds: float = SHERPA_VAD_MIN_MAPPED_TURN_SECONDS,
) -> list[tuple[float, float, int]]:
    """Map diarization turns from compacted timeline back to original audio.

    Any turn spanning a trimmed silence boundary (or spilling into a
    separator gap) is cleanly clipped and split onto the exact original
    speech intervals.
    """
    mapped: list[tuple[float, float, int]] = []
    for t_start, t_end, cluster in raw_turns:
        if t_end <= t_start:
            continue
        for c_start, c_end, orig_start, orig_end in intervals:
            if c_end <= t_start:
                continue
            if c_start >= t_end:
                break
            ov_start = max(t_start, c_start)
            ov_end = min(t_end, c_end)
            if ov_end - ov_start < min_turn_seconds:
                continue
            m_start = orig_start + (ov_start - c_start)
            m_end = min(orig_end, orig_start + (ov_end - c_start))
            if m_end - m_start >= min_turn_seconds:
                mapped.append((m_start, m_end, cluster))
    mapped.sort()
    return mapped


def _renumber_speakers(turns: list[tuple[float, float, int]]
                       ) -> list[tuple[float, float, str]]:
    """Map raw cluster ids to contiguous ``SPEAKER_00`` labels.

    Threshold clustering can leave gaps in the cluster numbering
    (e.g. speakers 00, 01, 03 with no 02); the labels handed to
    the transcript must be contiguous, in order of first
    appearance — the same convention as the pyannote full mode.
    """
    mapping: dict[int, str] = {}
    renumbered: list[tuple[float, float, str]] = []
    for start, end, cluster in turns:
        if cluster not in mapping:
            mapping[cluster] = f"SPEAKER_{len(mapping):02d}"
        renumbered.append((start, end, mapping[cluster]))
    return renumbered


@dataclass
class SherpaDiarizationResult:
    """What a sherpa diarization run produced."""

    # (start, end, "SPEAKER_00") turns, sorted by start time.
    turns: list[tuple[float, float, str]] = field(default_factory=list)
    speakers: list[str] = field(default_factory=list)
    model: str = EMBEDDING_MODEL_FILE
    segmentation_model: str = SEGMENTATION_TARBALL
    # "threshold" (auto) or "expected-count" (hint was given).
    clustering: str = "threshold"
    clustering_threshold: float = SHERPA_DEFAULT_CLUSTERING_THRESHOLD
    expected_speakers: int = SHERPA_DEFAULT_EXPECTED_SPEAKERS
    audio_duration_seconds: float | None = None
    wall_seconds: float = 0.0

    def to_dict(self) -> dict:
        return {"mode": MODE_NAME, "method": MODE_METHOD,
                "model": self.model,
                "segmentation_model": self.segmentation_model,
                "clustering": self.clustering,
                "clustering_threshold": self.clustering_threshold,
                "expected_speakers": self.expected_speakers,
                "audio_duration_seconds": self.audio_duration_seconds,
                "wall_seconds": round(self.wall_seconds, 2),
                "speakers": self.speakers,
                "turns": [{"start": round(s, 3), "end": round(e, 3),
                           "speaker": sp} for s, e, sp in self.turns]}


class SherpaDiarizer:
    """sherpa-onnx offline speaker diarization (CPU-first, VAD-gated).

    ``diarizer`` is injectable (tests pass a fake with the same
    ``process(samples)`` interface returning objects with
    ``.start`` / ``.end`` / ``.speaker``) so the class is testable
    without sherpa-onnx or the models. With a real pipeline,
    :meth:`diarize` optionally gates out long silence stretches via
    Silero VAD (``vad_enabled``), runs diarization on speech-only
    compacted audio, remaps turns back onto the original timeline,
    and returns generic ``SPEAKER_00``/``SPEAKER_01``… labels — no
    names are ever inferred; renaming is the Speaker Name Panel's
    job (``app.diarization.names``).
    """

    def __init__(self, model_dir: str | Path | None = None, *,
                 expected_speakers: int = SHERPA_DEFAULT_EXPECTED_SPEAKERS,
                 clustering_threshold: float
                 = SHERPA_DEFAULT_CLUSTERING_THRESHOLD,
                 num_threads: int = SHERPA_NUM_THREADS,
                 use_gpu: bool = True,
                 diarizer=None,
                 vad_enabled: bool | None = None,
                 vad_detector=None) -> None:
        self.model_dir = (Path(model_dir) if model_dir is not None
                          else SHERPA_DEFAULT_MODEL_DIR)
        (self.expected_speakers,
         self.clustering_threshold) = validate_sherpa_settings(
             expected_speakers, clustering_threshold)
        self.num_threads = num_threads
        self.use_gpu = bool(use_gpu)
        self._diarizer = diarizer  # injected (tests) or None -> lazy-load
        if vad_enabled is None:
            if diarizer is not None:
                vad_enabled = False
            else:
                try:
                    from app.config import VAD_DEFAULT_ENABLED, load_settings
                    vad_enabled = bool(load_settings().vad_enabled)
                except Exception:  # noqa: BLE001 — settings never break init
                    vad_enabled = True
        self.vad_enabled = bool(vad_enabled)
        self._vad_detector = vad_detector

    def _build_config(self, sherpa_onnx, seg_model: Path, emb_model: Path,
                      provider: str):
        if self.expected_speakers:
            clustering = sherpa_onnx.FastClusteringConfig(
                num_clusters=self.expected_speakers)
        else:
            clustering = sherpa_onnx.FastClusteringConfig(
                num_clusters=-1, threshold=self.clustering_threshold)
        return sherpa_onnx.OfflineSpeakerDiarizationConfig(
            segmentation=sherpa_onnx.OfflineSpeakerSegmentationModelConfig(
                pyannote=sherpa_onnx.OfflineSpeakerSegmentationPyannoteModelConfig(
                    model=str(seg_model)),
                num_threads=self.num_threads, provider=provider),
            embedding=sherpa_onnx.SpeakerEmbeddingExtractorConfig(
                model=str(emb_model), num_threads=self.num_threads,
                debug=0, provider=provider),
            clustering=clustering,
            min_duration_on=SHERPA_MIN_DURATION_ON,
            min_duration_off=SHERPA_MIN_DURATION_OFF)

    def _load_pipeline(self, progress_callback=None):
        if self._diarizer is not None:
            return self._diarizer
        try:
            import sherpa_onnx
        except ImportError as exc:
            raise SherpaNotInstalledError(sherpa_install_guide()) from exc
        seg_model, emb_model = ensure_sherpa_models(
            self.model_dir, progress_callback=progress_callback)
        provider = sherpa_provider(self.use_gpu)
        log_sherpa_provider("Sherpa diarization", provider)
        logger.info("Building sherpa diarization pipeline "
                    "(threshold=%.2f, expected_speakers=%d) …",
                    self.clustering_threshold, self.expected_speakers)
        config = self._build_config(sherpa_onnx, seg_model, emb_model, provider)
        if not config.validate():
            raise SherpaModelError(
                "sherpa-onnx rejected the diarization config — "
                "this is a bug, not a user error; please report it.")
        try:
            self._diarizer = sherpa_onnx.OfflineSpeakerDiarization(config)
        except Exception as exc:
            if provider == "cpu":
                raise
            logger.warning(
                "Sherpa diarization: provider %r failed (%s) — "
                "falling back to CPU", provider, exc)
            cpu_config = self._build_config(
                sherpa_onnx, seg_model, emb_model, "cpu")
            self._diarizer = sherpa_onnx.OfflineSpeakerDiarization(cpu_config)
        return self._diarizer

    def _detect_vad_regions(
        self, audio_path: Path, audio16k: np.ndarray
    ) -> list[tuple[float, float]] | None:
        if not self.vad_enabled:
            return None
        try:
            if self._vad_detector is not None:
                return self._vad_detector(audio_path, audio16k)
            from app.transcription import vad
            return vad.speech_regions(audio_path, audio16k)
        except Exception as exc:  # noqa: BLE001 — VAD never breaks diarization
            logger.warning(
                "Sherpa diarization VAD gate unavailable (%s); "
                "diarizing the full recording.", exc)
            return None

    def diarize(self, audio_path: str | Path, *,
                progress_callback=None) -> SherpaDiarizationResult:
        """Diarize one audio file. Returns speaker turns (start/end/label).

        The audio is resampled to 16 kHz (the models' rate) and
        passed to the pipeline as float32 samples. When Silero VAD is
        enabled and finds >=15% silence, silence stretches are skipped
        before segmentation and turns are mapped back onto the exact
        original timeline. ``progress_callback`` (if given) is called
        as ``(fraction, text)`` — start (0.0), running (0.5), done (1.0).
        """
        audio_path = Path(audio_path)
        if not audio_path.exists():
            raise FileNotFoundError(f"Audio file not found: {audio_path}")
        samples, rate = load_wav_mono(audio_path)
        audio16k = _resample_16k(samples, rate)
        duration = len(audio16k) / SHERPA_SAMPLE_RATE
        started = time.monotonic()

        # Optional Silero VAD gate: skip dead air before segmentation.
        vad_intervals: list[tuple[float, float, float, float]] | None = None
        process_audio = audio16k
        regions = self._detect_vad_regions(audio_path, audio16k)
        if regions is not None:
            if not regions:
                wall = time.monotonic() - started
                if progress_callback is not None:
                    progress_callback(1.0, "Diarization complete (no speech).")
                logger.info(
                    "Diarized %s (sherpa, VAD): no speech detected, skipped in %.2fs",
                    audio_path.name, wall)
                return SherpaDiarizationResult(
                    turns=[], speakers=[],
                    clustering=("expected-count" if self.expected_speakers
                                else "threshold"),
                    clustering_threshold=self.clustering_threshold,
                    expected_speakers=self.expected_speakers,
                    audio_duration_seconds=round(duration, 2),
                    wall_seconds=wall)
            speech_sec = sum(max(0.0, e - s) for s, e in regions)
            silence_ratio = (
                max(0.0, 1.0 - (speech_sec / duration)) if duration > 0 else 0.0
            )
            if silence_ratio >= SHERPA_VAD_MIN_SILENCE_RATIO:
                compact, intervals = _compact_speech_audio(audio16k, regions)
                if compact.size > 0 and intervals:
                    process_audio = compact
                    vad_intervals = intervals
                    logger.info(
                        "Sherpa diarization VAD gate: skipping %.0f%% silence "
                        "(%.1fs -> %.1fs across %d speech region(s))",
                        silence_ratio * 100.0, duration,
                        len(compact) / SHERPA_SAMPLE_RATE, len(intervals))

        if progress_callback is not None:
            progress_callback(0.0, "Loading sherpa diarization models…")
        diarizer = self._load_pipeline(progress_callback=progress_callback)
        if progress_callback is not None:
            progress_callback(0.5, "Diarizing — this takes a while…")
        segments = diarizer.process(process_audio).sort_by_start_time()
        wall = time.monotonic() - started
        raw_turns = [(float(s.start), float(s.end), int(s.speaker))
                     for s in segments]
        if vad_intervals is not None:
            raw_turns = _remap_turns_from_compact(raw_turns, vad_intervals)
        else:
            raw_turns.sort()
        turns = _renumber_speakers(raw_turns)
        speakers = sorted({label for _s, _e, label in turns})
        if progress_callback is not None:
            progress_callback(1.0, "Diarization complete.")
        result = SherpaDiarizationResult(
            turns=turns, speakers=speakers,
            clustering=("expected-count" if self.expected_speakers
                        else "threshold"),
            clustering_threshold=self.clustering_threshold,
            expected_speakers=self.expected_speakers,
            audio_duration_seconds=round(duration, 2),
            wall_seconds=wall)
        logger.info("Diarized %s (sherpa): %d turns, %d speakers, %.1fs",
                    audio_path.name, len(turns), len(speakers), wall)
        return result
