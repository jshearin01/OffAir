""""Chunked (near-live) transcription — PRD Phase 4.

:class:`ChunkedTranscriber` slices audio into windows and
transcribes one window at a time with the Phase 2 engine, so a
transcript grows progressively instead of appearing only at the
end. Two window schemes exist: the original fixed windows
(25 s, 0.5 s overlap) and pause-aware windows (see
:func:`pause_aware_windows`: 3 s min / 6 s target / 14 s max,
2 s overlap, cuts at pauses or quiet valleys where possible),
selected by the ``nearlive_pause_chunking`` setting. Speaker
labels are *provisional*: when mic + system chunk files are
available they come from the Phase 3 simple mode (dual-channel
energy); otherwise the label is ``"Provisional"``. A chunk's
segments are offset to absolute session time before they are
appended, and the overlap between consecutive chunks is
de-duplicated (a segment whose start falls inside the previous
chunk's overlap and whose text duplicates an already emitted
segment is dropped), so no audio is transcribed twice and no
word is lost at a boundary.

Two entry points:

* :meth:`ChunkedTranscriber.process_file` — chunk a finished WAV
  (the post-stop simulation / long-recording path).
* :meth:`ChunkedTranscriber.process_new_audio` — near-live during
  recording: given a growing WAV file, transcribe every newly
  completed window and advance the watermark. Callers pass a
  *snapshot* copy of the file (capture may still be writing the
  original), and the method never re-processes a window.

The engine is injectable (tests pass a fake); the default is a
real :class:`TranscriptionEngine` with the code-fallback model
(``NEARLIVE_DEFAULT_MODEL``) — callers pass the configured model
explicitly, and base keeps up with real time too (RTF ~0.135).
"""
from __future__ import annotations

import difflib
import json
import logging
import re
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable

import numpy as np

from app.diarization.simple import label_segments_dual, load_wav_mono
from app.storage.sessions import TRANSCRIPT_LIVE_FILE
from app.transcription.engine import Segment, TranscriptionEngine

logger = logging.getLogger("offair.nearlive")

DEFAULT_CHUNK_SECONDS = 25.0
DEFAULT_OVERLAP_SECONDS = 0.5
MIN_CHUNK_SECONDS = 5.0
MAX_CHUNK_SECONDS = 60.0
# Pause-aware chunking (Dec 2026): window duration bounds and the
# overlap between consecutive windows. The target is where a cut
# is wanted; a qualifying pause/valley at or after the target (up
# to the max) is taken as soon as it is observed, an early long
# pause (a finished turn) may cut after the min, and with no
# qualifying break by the max the cut falls back to the quietest
# boundary within +/-2 s of the target, then to a hard cut at the
# target. See pause_aware_windows().
PAUSE_CHUNK_MIN_SECONDS = 3.0
PAUSE_CHUNK_TARGET_SECONDS = 6.0
PAUSE_CHUNK_MAX_SECONDS = 14.0
PAUSE_CHUNK_OVERLAP_SECONDS = 2.0
# A valley is >=160 ms at least 10 dB below the active level; a
# pause is >=300 ms at least 20 dB below it and below -40 dBFS.
# An early cut (before the target) needs a >=600 ms pause.
_VALLEY_MIN_SECONDS = 0.16
_VALLEY_DROP_DB = 10.0
_PAUSE_MIN_SECONDS = 0.30
_PAUSE_DROP_DB = 20.0
_PAUSE_CEILING_DBFS = -40.0
_EARLY_PAUSE_MIN_SECONDS = 0.60
_QUIETEST_RADIUS_SECONDS = 2.0
_FRAME_SECONDS = 0.02
NEARLIVE_DEFAULT_MODEL = "tiny"
PROVISIONAL_LABEL = "Provisional"


@dataclass
class ChunkResult:
    """One transcribed chunk, with absolute (session) timestamps."""

    index: int
    start: float
    end: float
    segments: list[Segment] = field(default_factory=list)
    wall_seconds: float = 0.0

    @property
    def real_time_factor(self) -> float | None:
        duration = self.end - self.start
        return self.wall_seconds / duration if duration else None


def split_wav_into_chunks(wav_path: str | Path, *,
                          chunk_seconds: float = DEFAULT_CHUNK_SECONDS,
                          overlap_seconds: float | None = None,
                          pause_aware: bool = False
                          ) -> list[tuple[float, float]]:
    """[(start, end), ...] windows covering a WAV file.

    Fixed mode: windows are ``chunk_seconds`` long, overlapping by
    ``overlap_seconds`` (default 0.5 s); the last window is
    shortened to the file end (and dropped if it would be under
    1 s and is not the only window). Pause-aware mode
    (``pause_aware=True``): :func:`pause_aware_windows` with the
    3/6/14 s bounds and a 2 s overlap; ``chunk_seconds`` is
    ignored. Raises FileNotFoundError / ValueError for bad input.
    """
    if overlap_seconds is None:
        overlap_seconds = (PAUSE_CHUNK_OVERLAP_SECONDS if pause_aware
                           else DEFAULT_OVERLAP_SECONDS)
    if pause_aware:
        if not 0.0 <= overlap_seconds < PAUSE_CHUNK_MIN_SECONDS:
            raise ValueError(
                "overlap_seconds must be 0–"
                f"{PAUSE_CHUNK_MIN_SECONDS} in pause-aware mode, "
                f"got {overlap_seconds}")
        samples, rate = load_wav_mono(wav_path)
        if not len(samples) or not rate:
            raise ValueError(f"No audio in {wav_path}")
        return pause_aware_windows(
            samples, rate, final=True, overlap_seconds=overlap_seconds)
    if not MIN_CHUNK_SECONDS <= chunk_seconds <= MAX_CHUNK_SECONDS:
        raise ValueError(
            f"chunk_seconds must be {MIN_CHUNK_SECONDS}–{MAX_CHUNK_SECONDS}, "
            f"got {chunk_seconds}")
    if not 0.0 <= overlap_seconds < chunk_seconds:
        raise ValueError(
            f"overlap_seconds must be 0–chunk_seconds, got {overlap_seconds}")
    samples, rate = load_wav_mono(wav_path)
    duration = len(samples) / rate if rate else 0.0
    if duration <= 0:
        raise ValueError(f"No audio in {wav_path}")
    step = chunk_seconds - overlap_seconds
    windows: list[tuple[float, float]] = []
    start = 0.0
    while start < duration:
        end = min(duration, start + chunk_seconds)
        windows.append((round(start, 3), round(end, 3)))
        if end >= duration:
            break
        start += step
    # Drop a trailing sliver (<1 s) — its words are already covered
    # by the previous window's overlap.
    if len(windows) > 1 and windows[-1][1] - windows[-1][0] < 1.0:
        windows.pop()
    return windows

def _frame_db(samples: np.ndarray, rate: int) -> np.ndarray:
    """Per-20 ms-frame RMS level in dBFS (numpy only)."""
    frame = max(1, int(round(_FRAME_SECONDS * rate)))
    n = len(samples) // frame
    if n == 0:
        return np.empty(0, dtype=np.float64)
    frames = np.asarray(samples[:n * frame], dtype=np.float64)
    frames = frames.reshape(n, frame)
    rms = np.sqrt(np.mean(frames * frames, axis=1))
    return 20.0 * np.log10(rms + 1e-9)


def _runs(mask: np.ndarray) -> list[tuple[int, int]]:
    """[(start_frame, end_frame), ...] runs of True in ``mask``."""
    if len(mask) == 0:
        return []
    edges = np.diff(np.concatenate(([0], mask.view(np.int8), [0])))
    starts = np.flatnonzero(edges == 1)
    ends = np.flatnonzero(edges == -1)
    return list(zip(starts.tolist(), ends.tolist()))


def _choose_pause_cut(samples: np.ndarray, rate: int, start: float,
                      available_end: float, *, final: bool,
                      min_seconds: float = PAUSE_CHUNK_MIN_SECONDS,
                      target_seconds: float = PAUSE_CHUNK_TARGET_SECONDS,
                      max_seconds: float = PAUSE_CHUNK_MAX_SECONDS
                      ) -> float | None:
    """End time of the next pause-aware window, or None to wait.

    ``available_end`` is how much audio exists (the file end for a
    finished recording, the snapshot end live). With ``final``
    False a cut is returned only once it is *settled* — a
    qualifying break has been observed, or the max window is fully
    available so the quietest-boundary fallback can be decided —
    so live windows never depend on poll timing. With ``final``
    True the remaining audio is always covered: a tail no longer
    than the max is one last window.
    """
    remaining = available_end - start
    if remaining <= 0:
        return None
    if final and remaining <= max_seconds:
        return round(available_end, 3)
    if remaining < min_seconds:
        return round(available_end, 3) if final else None
    search_end = min(start + max_seconds, available_end)
    i0 = max(0, int(start * rate))
    i1 = min(len(samples), int(search_end * rate))
    db = _frame_db(samples[i0:i1], rate)
    if len(db) == 0:
        return round(min(start + target_seconds, available_end), 3)
    # Active level: the loud end of this window, robust to the
    # pauses inside it. On near-silence every frame qualifies as a
    # valley, which is fine — cutting silence anywhere loses
    # nothing, and the earliest qualifying cut wins.
    active = float(np.percentile(db, 90))
    valley = db <= active - _VALLEY_DROP_DB
    pause = db <= min(active - _PAUSE_DROP_DB, _PAUSE_CEILING_DBFS)
    frame = _FRAME_SECONDS

    def candidates(mask, min_run):
        out = []
        for a, b in _runs(mask):
            if (b - a) * frame < min_run - 1e-9:
                continue
            run_start, run_end = start + a * frame, start + b * frame
            # The cut sits inside the break, never before the min
            # or after the max; a break straddling a bound is
            # clipped to it.
            lo = max(run_start, start + min_seconds)
            hi = min(run_end, start + max_seconds)
            if hi < lo:
                continue
            cut = min(max((run_start + run_end) / 2.0, lo), hi)
            out.append((cut, run_start, run_end))
        return out

    breaks = candidates(valley, _VALLEY_MIN_SECONDS)
    # 1. First qualifying break at/after the target (a pause is a
    #    valley too, so this covers both; pauses are not waited
    #    for past an earlier valley — that would trade seconds of
    #    live latency for a marginally quieter cut).
    for cut, run_start, run_end in breaks:
        if cut >= start + target_seconds - 1e-9:
            if not final and available_end < cut + _VALLEY_MIN_SECONDS / 2:
                return None  # break not yet confirmed; wait a tick
            return round(cut, 3)
    # 2. An early long pause: a finished turn before the target.
    early = [c for c in candidates(pause, _EARLY_PAUSE_MIN_SECONDS)
             if c[0] < start + target_seconds]
    if early:
        cut = early[-1][0]
        if not final and available_end < cut + _EARLY_PAUSE_MIN_SECONDS / 2:
            return None
        return round(cut, 3)
    if not final and available_end < start + max_seconds - 1e-9:
        return None  # a break may still arrive before the max
    # 3. Quietest boundary within +/-2 s of the target: the frame
    #    with the lowest smoothed level (160 ms mean), ties broken
    #    toward the target. On constant-level audio this is the
    #    target itself — the overlapped hard cut, last resort.
    lo = max(min_seconds, target_seconds - _QUIETEST_RADIUS_SECONDS)
    hi = min(max_seconds, target_seconds + _QUIETEST_RADIUS_SECONDS,
             remaining)
    f_lo, f_hi = int(lo / frame), max(int(lo / frame) + 1, int(hi / frame))
    f_hi = min(f_hi, len(db))
    if f_hi <= f_lo:
        return round(start + min(target_seconds, remaining), 3)
    width = max(1, int(round(_VALLEY_MIN_SECONDS / frame)))
    smoothed = np.convolve(db, np.ones(width) / width, mode="same")
    window = smoothed[f_lo:f_hi]
    quietest = float(np.min(window))
    near = np.flatnonzero(window <= quietest + 0.5) + f_lo
    best = min(near.tolist(),
               key=lambda f: abs(start + f * frame
                                 - (start + target_seconds)))
    return round(start + best * frame, 3)


def pause_aware_windows(samples: np.ndarray, rate: int, *,
                        start: float = 0.0,
                        available_end: float | None = None,
                        final: bool = True,
                        min_seconds: float = PAUSE_CHUNK_MIN_SECONDS,
                        target_seconds: float = PAUSE_CHUNK_TARGET_SECONDS,
                        max_seconds: float = PAUSE_CHUNK_MAX_SECONDS,
                        overlap_seconds: float = PAUSE_CHUNK_OVERLAP_SECONDS
                        ) -> list[tuple[float, float]]:
    """Pause/valley-aware [(start, end), ...] windows over samples.

    Windows are ``min_seconds``–``max_seconds`` long (the final
    tail may be shorter), consecutive windows overlap by
    ``overlap_seconds``, and every cut prefers a pause, then a
    >=160 ms valley >=10 dB below the active level, then the
    quietest boundary within +/-2 s of the target cut, with a
    hard cut at the target only when the audio gives no quieter
    boundary. With ``final`` False only settled windows are
    returned (see :func:`_choose_pause_cut`); the caller advances
    its watermark to the last window's end and calls again with
    ``start`` at watermark minus overlap when more audio exists.
    """
    if rate <= 0:
        raise ValueError(f"sample rate must be positive, got {rate}")
    duration = len(samples) / rate
    end_limit = duration if available_end is None else min(
        available_end, duration)
    windows: list[tuple[float, float]] = []
    cursor = float(start)
    while cursor < end_limit - 1e-9:
        cut = _choose_pause_cut(
            samples, rate, cursor, end_limit, final=final,
            min_seconds=min_seconds, target_seconds=target_seconds,
            max_seconds=max_seconds)
        if cut is None or cut <= cursor + 1e-9:
            break
        windows.append((round(cursor, 3), round(cut, 3)))
        if cut >= end_limit - 1e-9:
            break
        cursor = max(cursor + 0.1, cut - overlap_seconds)
    return windows


def _write_chunk_wav(samples: np.ndarray, rate: int, start: float,
                     end: float, out_path: Path) -> Path:
    """Write one window of samples to a WAV file (soundfile, int16)."""
    import soundfile as sf

    i0 = max(0, int(start * rate))
    i1 = min(len(samples), int(end * rate))
    sf.write(str(out_path), samples[i0:i1], rate, subtype="PCM_16")
    return out_path


def save_live_transcript(session_dir: str | Path, *, model: str,
                         segments: list[Segment], chunks_done: int,
                         watermark_seconds: float) -> Path:
    """Write the progressive live transcript (``transcript-live.json``).

    Same payload shape as ``transcript.json`` plus ``"live": true``,
    ``chunks_done`` and ``watermark_seconds``. Written after every
    live chunk during recording; it is the crash-recovery record,
    not a substitute for the final ``transcript.json``.
    """
    payload = {
        "live": True,
        "model": model,
        "chunks_done": chunks_done,
        "watermark_seconds": round(float(watermark_seconds), 3),
        "segments": [s.to_dict() for s in segments],
    }
    path = Path(session_dir) / TRANSCRIPT_LIVE_FILE
    path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    return path


def load_live_transcript(session_dir: str | Path) -> dict | None:
    """Load a saved live transcript, or None when there is none.

    Returns the payload dict with ``"segments"`` as a list of
    :class:`Segment`. Raises on a corrupt file — the caller falls
    back to the full-file path then.
    """
    path = Path(session_dir) / TRANSCRIPT_LIVE_FILE
    if not path.exists():
        return None
    payload = json.loads(path.read_text(encoding="utf-8"))
    return {
        "live": bool(payload.get("live", True)),
        "model": payload.get("model"),
        "chunks_done": int(payload.get("chunks_done", 0)),
        "watermark_seconds": float(payload.get("watermark_seconds", 0.0)),
        "segments": [Segment.from_dict(d)
                     for d in payload.get("segments", [])],
    }


class ChunkedTranscriber:
    """Transcribe audio in windows, progressively.

    Fixed 25 s windows by default; with ``pause_chunking`` the
    pause-aware 3/6/14 s windows (2 s overlap) instead — the
    ``nearlive_pause_chunking`` setting. ``chunk_seconds`` only
    applies to fixed mode.

    ``on_chunk`` is called after each window with the
    :class:`ChunkResult` (absolute timestamps); ``on_segment`` is
    called per segment as it is appended. ``engine`` is an injected
    :class:`TranscriptionEngine` (or a fake with ``transcribe_file``
    returning a ``TranscriptionResult``); with ``None`` a real engine
    is created lazily with ``model``.
    """

    def __init__(self, *, chunk_seconds: float = DEFAULT_CHUNK_SECONDS,
                 overlap_seconds: float | None = None,
                 pause_chunking: bool = False,
                 model: str = NEARLIVE_DEFAULT_MODEL,
                 engine: TranscriptionEngine | None = None,
                 use_gpu: bool = True,
                 on_chunk=None, on_segment=None,
                 is_cancelled: Callable[[], bool] | None = None) -> None:
        if not MIN_CHUNK_SECONDS <= chunk_seconds <= MAX_CHUNK_SECONDS:
            raise ValueError(
                f"chunk_seconds must be {MIN_CHUNK_SECONDS}–"
                f"{MAX_CHUNK_SECONDS}, got {chunk_seconds}")
        if overlap_seconds is None:
            overlap_seconds = (PAUSE_CHUNK_OVERLAP_SECONDS
                               if pause_chunking
                               else DEFAULT_OVERLAP_SECONDS)
        limit = (PAUSE_CHUNK_MIN_SECONDS if pause_chunking
                 else chunk_seconds)
        if not 0.0 <= overlap_seconds < limit:
            raise ValueError("overlap_seconds must be < chunk_seconds")
        self.chunk_seconds = chunk_seconds
        self.overlap_seconds = overlap_seconds
        self.pause_chunking = bool(pause_chunking)
        self.model = model
        self._engine = engine
        self.use_gpu = bool(use_gpu)
        self.on_chunk = on_chunk
        self.on_segment = on_segment
        # Passed through to the engine per chunk (see
        # TranscriptionEngine.transcribe_file): a cancelled chunk
        # returns its partial segments instead of raising.
        self.is_cancelled = is_cancelled
        self.segments: list[Segment] = []
        self.chunks_done = 0
        self.total_wall_seconds = 0.0
        self._watermark = 0.0  # end of the last fully processed window
        self._seen: set[tuple[float, str]] = set()

    @property
    def watermark_seconds(self) -> float:
        """End of the last fully processed window (seconds of audio)."""
        return self._watermark

    # ------------------------------------------------------------ live -----
    def save_live(self, session_dir: str | Path) -> Path:
        """Write this chunker's progressive live transcript."""
        return save_live_transcript(
            session_dir, model=self.model, segments=self.segments,
            chunks_done=self.chunks_done,
            watermark_seconds=self._watermark)

    def restore_live_state(self, *, segments: list[Segment],
                           chunks_done: int,
                           watermark_seconds: float) -> None:
        """Seed this chunker from a saved live transcript.

        The dedup set is rebuilt from the live segments, so a
        finalize tail pass never re-emits a word the live pass
        already produced.
        """
        self.segments = list(segments)
        self.chunks_done = chunks_done
        self._watermark = float(watermark_seconds)
        self._seen = {(round(s.start, 1), s.text.strip())
                      for s in segments}

    # ------------------------------------------------------------ engine ---
    def _get_engine(self) -> TranscriptionEngine:
        if self._engine is None:
            self._engine = TranscriptionEngine(
                model_size=self.model, use_gpu=self.use_gpu)
        return self._engine

    def unload(self) -> None:
        """Drop the Whisper model and reclaim memory."""
        if self._engine is not None:
            self._engine.unload()

    # --------------------------------------------------------- deduping ---
    @staticmethod
    def _norm_words(text: str) -> list[str]:
        return re.sub(r"[^a-z0-9' ]", " ", text.lower()).split()

    def _append(self, segment: Segment) -> bool:
        """Append a segment unless it duplicates one already emitted.

        Three overlap defences, in order: an exact duplicate
        (start to 0.1 s + text); a segment ending at or before the
        watermark (its audio was fully inside the previous window,
        so the previous copy is the record); and word stitching —
        a segment starting before the watermark whose opening
        words repeat the tail of what was already emitted has
        those words trimmed (the 2 s pause-aware overlap routinely
        re-emits the previous sentence with a shifted start, which
        exact matching alone cannot catch). Returns True if the
        (possibly trimmed) segment was appended.
        """
        key = (round(segment.start, 1), segment.text.strip())
        if key in self._seen:
            return False
        if self.segments and segment.start < self._watermark - 0.05:
            if segment.end <= self._watermark + 0.2:
                return False
            words = segment.text.split()
            norm = self._norm_words(segment.text)
            emitted: list[str] = []
            for prev in self.segments[-4:]:
                emitted.extend(self._norm_words(prev.text))
            emitted = emitted[-60:]
            trim = 0
            for k in range(min(len(norm), len(emitted)), 1, -1):
                if emitted[-k:] == norm[:k]:
                    trim = k
                    break
            if not trim and segment.start <= self._watermark - max(
                    0.75, self.overlap_seconds / 2):
                # Fuzzy stitch: the overlap copy often differs by
                # a word or two ("friday 7th november" vs "friday
                # the 7th of november"), so exact suffix matching
                # misses it. Chain matching blocks from this
                # segment's opening to near the emitted tail's end
                # and trim through the last one. Gated to segments
                # starting well inside the overlap, so a genuinely
                # new segment that merely resembles the previous
                # one is never trimmed.
                matcher = difflib.SequenceMatcher(
                    None, emitted, norm, autojunk=False)
                blocks = [(a, b, n) for a, b, n
                          in matcher.get_matching_blocks() if n]
                if blocks and blocks[0][1] <= 3 and blocks[0][2] >= 2:
                    matched = 0
                    last_end = 0
                    for a, b, n in blocks:
                        if b > last_end + 3:
                            break
                        matched += n
                        last_end = b + n
                        if a + n >= len(emitted) - 2 and matched >= 4:
                            trim = last_end
            if trim >= len(words):
                return False
            if trim:
                span = segment.end - segment.start
                segment = Segment(
                    start=segment.start + span * trim / len(words),
                    end=segment.end,
                    text=" ".join(words[trim:]),
                    speaker=segment.speaker)
                key = (round(segment.start, 1), segment.text.strip())
                if key in self._seen:
                    return False
        self._seen.add(key)
        self.segments.append(segment)
        if self.on_segment is not None:
            self.on_segment(segment)
        return True

    # ------------------------------------------------------------ chunks ---
    def _transcribe_window(self, samples: np.ndarray, rate: int,
                           start: float, end: float, index: int,
                           work_dir: Path,
                           mic_samples: np.ndarray | None = None,
                           system_samples: np.ndarray | None = None
                           ) -> ChunkResult:
        """Transcribe one window; offset segments to absolute time."""
        chunk_path = work_dir / f"chunk-{index:03d}.wav"
        _write_chunk_wav(samples, rate, start, end, chunk_path)
        engine = self._get_engine()
        started = time.monotonic()
        # Near-live chunks are not VAD-gated: the gate applies
        # to whole-file transcription only (see
        # app/transcription/vad.py), chunk behaviour is
        # unchanged.
        transcribe_kwargs: dict = {"use_vad": False}
        if self.is_cancelled is not None:
            transcribe_kwargs["is_cancelled"] = self.is_cancelled
        result = engine.transcribe_file(chunk_path, **transcribe_kwargs)
        wall = time.monotonic() - started
        self.total_wall_seconds += wall
        segments = [Segment(start=s.start + start, end=s.end + start,
                            text=s.text, speaker=PROVISIONAL_LABEL)
                    for s in result.segments]
        # Provisional speaker labels from dual-channel energy, when
        # both tracks are available for this window.
        if mic_samples is not None and system_samples is not None:
            labelled = label_segments_dual(
                segments, mic_samples, rate, system_samples, rate)
            for seg, lab in zip(segments, labelled):
                seg.speaker = lab.speaker
        kept = [s for s in segments if self._append(s)]
        chunk = ChunkResult(index=index, start=start, end=end,
                            segments=kept, wall_seconds=wall)
        self.chunks_done += 1
        if self.on_chunk is not None:
            self.on_chunk(chunk)
        logger.info("Near-live chunk %d [%.1f–%.1f]: %d segments in %.1fs "
                    "(RTF %.2f)", index, start, end, len(kept), wall,
                    chunk.real_time_factor or 0)
        return chunk

    def process_file(self, wav_path: str | Path, *,
                     work_dir: str | Path | None = None,
                     mic_path: str | Path | None = None,
                     system_path: str | Path | None = None
                     ) -> list[ChunkResult]:
        """Chunk a finished WAV and transcribe it progressively.

        Returns one ChunkResult per window. ``work_dir`` (default:
        a ``nearlive-chunks`` folder next to the audio) holds the
        temporary chunk WAVs; they are removed afterwards. With
        ``mic_path`` / ``system_path`` given, provisional labels
        come from dual-channel energy instead of ``"Provisional"``.
        """
        wav_path = Path(wav_path)
        samples, rate = load_wav_mono(wav_path)
        mic_samples = mic_rate = None
        sys_samples = sys_rate = None
        if mic_path is not None and system_path is not None:
            mic_samples, mic_rate = load_wav_mono(mic_path)
            sys_samples, sys_rate = load_wav_mono(system_path)
        if self.pause_chunking:
            windows = pause_aware_windows(
                samples, rate, final=True,
                overlap_seconds=self.overlap_seconds)
        else:
            windows = split_wav_into_chunks(
                wav_path, chunk_seconds=self.chunk_seconds,
                overlap_seconds=self.overlap_seconds)
        work = Path(work_dir) if work_dir else wav_path.parent / "nearlive-chunks"
        work.mkdir(parents=True, exist_ok=True)
        results: list[ChunkResult] = []
        try:
            for i, (start, end) in enumerate(windows):
                if self.is_cancelled is not None and self.is_cancelled():
                    break
                results.append(self._transcribe_window(
                    samples, rate, start, end, i, work,
                    mic_samples=mic_samples, system_samples=sys_samples))
                self._watermark = end
        finally:
            for tmp in work.glob("chunk-*.wav"):
                try:
                    tmp.unlink()
                except OSError:
                    pass
        return results

    def process_new_audio(self, wav_path: str | Path, *,
                          work_dir: str | Path | None = None,
                          mic_path: str | Path | None = None,
                          system_path: str | Path | None = None
                          ) -> list[ChunkResult]:
        """Near-live during recording: transcribe newly completed windows.

        Reads the (possibly still growing) WAV, transcribes every
        full window ending before the current watermark, and advances
        the watermark. Windows that are not yet complete are left
        for the next call. Returns the chunks transcribed in this
        call (possibly empty). Callers should pass a snapshot copy
        of the file if capture is still writing the original.
        """
        wav_path = Path(wav_path)
        samples, rate = load_wav_mono(wav_path)
        duration = len(samples) / rate if rate else 0.0
        # Windows are anchored at the watermark (minus the overlap),
        # not at zero: precomputed windows anchored at 0 would skip
        # the audio between the watermark and the next window start.
        # Only *full* windows are transcribed live — a partial tail
        # is left for the next call (or for process_file at stop).
        anchor = max(0.0, self._watermark - self.overlap_seconds)
        if self.pause_chunking:
            # Only settled windows: a cut at an observed break, or
            # the quietest-boundary fallback once the max window
            # is fully available. Anything else waits for the
            # next poll, so windows do not depend on poll timing.
            due = pause_aware_windows(
                samples, rate, start=anchor, available_end=duration,
                final=False, overlap_seconds=self.overlap_seconds)
        else:
            step = self.chunk_seconds - self.overlap_seconds
            due = []
            start = anchor
            while start + self.chunk_seconds <= duration + 1e-6:
                due.append((round(start, 3),
                            round(start + self.chunk_seconds, 3)))
                start += step
        if not due:
            return []
        mic_samples = sys_samples = None
        if mic_path is not None and system_path is not None:
            mic_samples, _ = load_wav_mono(mic_path)
            sys_samples, _ = load_wav_mono(system_path)
        work = Path(work_dir) if work_dir else wav_path.parent / "nearlive-chunks"
        work.mkdir(parents=True, exist_ok=True)
        results: list[ChunkResult] = []
        base_index = self.chunks_done
        try:
            for i, (start, end) in enumerate(due):
                if self.is_cancelled is not None and self.is_cancelled():
                    break
                index = base_index + i
                results.append(self._transcribe_window(
                    samples, rate, start, end, index, work,
                    mic_samples=mic_samples, system_samples=sys_samples))
                self._watermark = end
        finally:
            for tmp in work.glob("chunk-*.wav"):
                try:
                    tmp.unlink()
                except OSError:
                    pass
        return results

    def finish(self, wav_path: str | Path, *,
               work_dir: str | Path | None = None,
               mic_path: str | Path | None = None,
               system_path: str | Path | None = None
               ) -> list[ChunkResult]:
        """Transcribe everything after the watermark to the end of file.

        The Stop/finalize tail pass: first any full windows still
        due (e.g. live transcription died early, or the last poll
        tick was minutes ago), then the final partial window —
        audio from ``watermark − overlap`` to the file end — as one
        chunk, however short it is: a sub-1 s sliver is still
        transcribed when it holds audio past the watermark (its
        words are new — only the overlap part was covered before),
        and only a tail with no new audio at all is skipped.
        Segments go through the same dedup as live chunks, so
        merging live + tail never duplicates a word. After this
        call the watermark is the file duration. When
        ``is_cancelled`` fires the remaining windows are skipped
        and the chunks done so far are returned.
        """
        wav_path = Path(wav_path)
        results = self.process_new_audio(
            wav_path, work_dir=work_dir, mic_path=mic_path,
            system_path=system_path)
        samples, rate = load_wav_mono(wav_path)
        duration = len(samples) / rate if rate else 0.0
        start = max(0.0, self._watermark - self.overlap_seconds)
        if duration <= self._watermark:
            # Nothing past the watermark: no new audio to transcribe.
            return results
        if self.is_cancelled is not None and self.is_cancelled():
            return results
        mic_samples = sys_samples = None
        if mic_path is not None and system_path is not None:
            mic_samples, _ = load_wav_mono(mic_path)
            sys_samples, _ = load_wav_mono(system_path)
        work = (Path(work_dir) if work_dir
                else wav_path.parent / "nearlive-chunks")
        work.mkdir(parents=True, exist_ok=True)
        try:
            results.append(self._transcribe_window(
                samples, rate, start, duration, self.chunks_done, work,
                mic_samples=mic_samples, system_samples=sys_samples))
            self._watermark = duration
        finally:
            for tmp in work.glob("chunk-*.wav"):
                try:
                    tmp.unlink()
                except OSError:
                    pass
        return results
