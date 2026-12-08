"""Unit tests — Phase 4 near-live chunked transcription (fake engine)."""
from pathlib import Path

import numpy as np
import pytest
import soundfile as sf

from app.nearlive.chunker import (
    ChunkedTranscriber,
    split_wav_into_chunks,
)
from app.transcription.engine import Segment, TranscriptionResult


def _write_tone_wav(path, duration=61.0, rate=16000, freq=440.0):
    t = np.arange(int(duration * rate)) / rate
    samples = (0.3 * np.sin(2 * np.pi * freq * t)).astype(np.float32)
    sf.write(str(path), samples, rate, subtype="PCM_16")
    return path


class FakeEngine:
    """Fake Whisper: two 2 s segments per chunk, text names the chunk file."""

    def __init__(self):
        self.calls = []

    def transcribe_file(self, audio_path, **kwargs):
        self.calls.append(Path(audio_path).name)
        return TranscriptionResult(
            segments=[Segment(0.0, 2.0, f"hello from {Path(audio_path).name}"),
                      Segment(2.0, 4.0, "world")],
            model="tiny", audio_duration_seconds=4.0, wall_seconds=0.1)

    def unload(self):
        pass


# ------------------------------------------------------------ window split ---
def test_split_wav_into_chunks_covers_audio(tmp_path):
    wav = _write_tone_wav(tmp_path / "a.wav", duration=61.0)
    windows = split_wav_into_chunks(wav, chunk_seconds=25.0,
                                    overlap_seconds=0.5)
    assert windows[0] == (0.0, 25.0)
    assert windows[1] == (24.5, 49.5)
    assert windows[2][0] == 49.0 and windows[2][1] == pytest.approx(61.0)
    # Coverage: every second of audio is in at least one window.
    covered = np.zeros(61, dtype=bool)
    for start, end in windows:
        covered[int(start):int(end) + 1] = True
    assert covered.all()


def test_split_short_audio_is_one_window(tmp_path):
    wav = _write_tone_wav(tmp_path / "a.wav", duration=10.0)
    assert split_wav_into_chunks(wav) == [(0.0, 10.0)]


def test_split_validation(tmp_path):
    wav = _write_tone_wav(tmp_path / "a.wav", duration=10.0)
    with pytest.raises(ValueError, match="chunk_seconds"):
        split_wav_into_chunks(wav, chunk_seconds=2.0)
    with pytest.raises(ValueError, match="chunk_seconds"):
        split_wav_into_chunks(wav, chunk_seconds=120.0)
    with pytest.raises(ValueError, match="overlap_seconds"):
        split_wav_into_chunks(wav, overlap_seconds=25.0)
    with pytest.raises(FileNotFoundError):
        split_wav_into_chunks(tmp_path / "missing.wav")


# ------------------------------------------------------- chunked transcriber ---
def test_process_file_offsets_segments_and_appends_in_order(tmp_path):
    wav = _write_tone_wav(tmp_path / "a.wav", duration=61.0)
    engine = FakeEngine()
    transcriber = ChunkedTranscriber(engine=engine)
    chunks = transcriber.process_file(wav, work_dir=tmp_path / "work")
    assert len(chunks) == 3
    assert transcriber.chunks_done == 3
    # Chunk 1's segments are offset by its 24.5 s start.
    assert chunks[1].segments[0].start == pytest.approx(24.5)
    assert chunks[1].segments[0].end == pytest.approx(26.5)
    # All segments are in time order and carry the provisional label.
    starts = [s.start for s in transcriber.segments]
    assert starts == sorted(starts)
    assert all(s.speaker == "Provisional" for s in transcriber.segments)
    # No chunk WAVs are left behind.
    assert list((tmp_path / "work").glob("chunk-*.wav")) == []
    assert len(engine.calls) == 3


def test_chunk_overlap_dedupes_second_copy(tmp_path):
    # Fake engine returns the same "world" segment in every chunk;
    # the overlap copy (same start to 0.1 s + same text) is dropped.
    wav = _write_tone_wav(tmp_path / "a.wav", duration=61.0)
    engine = FakeEngine()
    transcriber = ChunkedTranscriber(engine=engine)
    transcriber.process_file(wav, work_dir=tmp_path / "work")
    texts = [s.text for s in transcriber.segments]
    # "world" appears once per chunk (different starts), not twice
    # per overlap — and the first chunk's hello is kept once.
    assert texts.count("world") == 3
    assert len(texts) == len(set(
        (round(s.start, 1), s.text) for s in transcriber.segments))


def test_provisional_labels_from_dual_channel_energy(tmp_path):
    # Mic loud in the first half, system loud in the second half.
    rate = 16000
    t = np.arange(int(61 * rate)) / rate
    mic = np.where(t < 30, 0.3 * np.sin(2 * np.pi * 440 * t), 0.001)
    system = np.where(t < 30, 0.001, 0.3 * np.sin(2 * np.pi * 440 * t))
    mic_path = tmp_path / "mic.wav"
    sys_path = tmp_path / "system.wav"
    combined = tmp_path / "combined.wav"
    sf.write(str(mic_path), mic.astype(np.float32), rate, subtype="PCM_16")
    sf.write(str(sys_path), system.astype(np.float32), rate, subtype="PCM_16")
    sf.write(str(combined), (mic + system).astype(np.float32), rate,
             subtype="PCM_16")
    transcriber = ChunkedTranscriber(engine=FakeEngine())
    transcriber.process_file(combined, work_dir=tmp_path / "work",
                             mic_path=mic_path, system_path=sys_path)
    labels = {s.speaker for s in transcriber.segments}
    assert "You" in labels and "Remote" in labels
    early = [s for s in transcriber.segments if s.start < 25]
    assert all(s.speaker == "You" for s in early)


def test_process_new_audio_advances_watermark(tmp_path):
    wav = _write_tone_wav(tmp_path / "a.wav", duration=30.0)
    engine = FakeEngine()
    transcriber = ChunkedTranscriber(engine=engine)
    first = transcriber.process_new_audio(wav, work_dir=tmp_path / "work")
    # Only the one full 25 s window is due; the 5 s tail waits.
    assert len(first) == 1 and first[0].start == 0.0
    # Nothing new: the same file again transcribes nothing.
    assert transcriber.process_new_audio(wav, work_dir=tmp_path / "work") == []
    # Grow the file to 61 s: the next call picks up the window
    # anchored at the watermark (25 s) minus the overlap (24.5 s).
    _write_tone_wav(tmp_path / "a.wav", duration=61.0)
    second = transcriber.process_new_audio(wav, work_dir=tmp_path / "work")
    assert len(second) == 1
    assert second[0].start == pytest.approx(24.5)
    assert second[0].end == pytest.approx(49.5)
    starts = [s.start for s in transcriber.segments]
    assert starts == sorted(starts)
    # The 49.5–61 s tail is partial live; process_file finishes it.
    rest = transcriber.process_file(wav, work_dir=tmp_path / "work")
    assert rest[-1].end == pytest.approx(61.0)


def test_chunked_transcriber_validation():
    with pytest.raises(ValueError, match="chunk_seconds"):
        ChunkedTranscriber(chunk_seconds=2.0)
    with pytest.raises(ValueError, match="overlap_seconds"):
        ChunkedTranscriber(overlap_seconds=25.0)


def test_process_file_missing_audio_raises(tmp_path):
    transcriber = ChunkedTranscriber(engine=FakeEngine())
    with pytest.raises(FileNotFoundError):
        transcriber.process_file(tmp_path / "missing.wav")


# ------------------------------------------------ pause-aware chunking -----
from app.nearlive.chunker import pause_aware_windows  # noqa: E402


def _speech_like_wav(path, duration=20.0, rate=16000, gaps=(), quiet=()):
    t = np.arange(int(duration * rate)) / rate
    samples = (0.3 * np.sin(2 * np.pi * 440 * t)).astype(np.float32)
    for a, b in gaps:
        samples[int(a * rate):int(b * rate)] = 0.0
    for a, b, amp in quiet:
        tt = np.arange(int(a * rate), int(b * rate)) / rate
        samples[int(a * rate):int(b * rate)] = (
            amp * np.sin(2 * np.pi * 440 * tt)).astype(np.float32)
    sf.write(str(path), samples, rate, subtype="PCM_16")
    return samples, rate


def test_pause_aware_cut_at_pause_after_target(tmp_path):
    samples, rate = _speech_like_wav(tmp_path / "a.wav", gaps=[(6.5, 7.5)])
    windows = pause_aware_windows(samples, rate)
    # Cut inside the pause, next window overlaps by 2 s.
    assert 6.5 <= windows[0][1] <= 7.5
    assert windows[1][0] == pytest.approx(windows[0][1] - 2.0)


def test_pause_aware_cut_at_valley(tmp_path):
    # 0.06 amplitude is >10 dB below the 0.3 active level but not
    # a pause (above the -40 dBFS pause ceiling): a valley cut.
    samples, rate = _speech_like_wav(
        tmp_path / "a.wav", quiet=[(6.2, 6.6, 0.06)])
    windows = pause_aware_windows(samples, rate)
    assert 6.2 <= windows[0][1] <= 6.6


def test_pause_aware_early_long_pause_cuts_before_target(tmp_path):
    samples, rate = _speech_like_wav(tmp_path / "a.wav", gaps=[(4.0, 5.0)])
    windows = pause_aware_windows(samples, rate)
    assert 4.0 <= windows[0][1] <= 5.0
    assert windows[0][1] - windows[0][0] >= 3.0  # min bound


def test_pause_aware_continuous_audio_hard_cut_at_target(tmp_path):
    samples, rate = _speech_like_wav(tmp_path / "a.wav", duration=30.0)
    windows = pause_aware_windows(samples, rate)
    # No break anywhere: quietest boundary ties everywhere, so
    # the cut is the target itself; bounds always respected.
    assert windows[0] == (0.0, 6.0)
    for start, end in windows[:-1]:
        assert 3.0 <= end - start <= 14.0
    assert windows[-1][1] == pytest.approx(30.0)


def test_pause_aware_bounds_and_coverage(tmp_path):
    gaps = [(7.0, 7.6), (15.0, 16.0), (23.5, 24.0), (40.0, 41.0)]
    samples, rate = _speech_like_wav(
        tmp_path / "a.wav", duration=61.0, gaps=gaps)
    windows = pause_aware_windows(samples, rate)
    assert windows[0][0] == 0.0
    assert windows[-1][1] == pytest.approx(61.0)
    for (s0, e0), (s1, e1) in zip(windows, windows[1:]):
        assert s1 == pytest.approx(e0 - 2.0)  # 2 s overlap
        assert 3.0 <= e0 - s0 <= 14.0
    covered = np.zeros(61, dtype=bool)
    for start, end in windows:
        covered[int(start):int(end) + 1] = True
    assert covered.all()


def test_pause_aware_live_waits_for_settled_cut(tmp_path):
    # 8 s of continuous audio: no break yet and the 14 s max is
    # not available, so nothing is due live.
    samples, rate = _speech_like_wav(tmp_path / "a.wav", duration=8.0)
    assert pause_aware_windows(samples, rate, final=False) == []
    # With a pause after the target the first window is settled.
    samples, rate = _speech_like_wav(
        tmp_path / "b.wav", duration=8.0, gaps=[(6.5, 7.5)])
    windows = pause_aware_windows(samples, rate, final=False)
    assert len(windows) == 1 and 6.5 <= windows[0][1] <= 7.5


def test_split_wav_pause_aware_flag(tmp_path):
    wav = tmp_path / "a.wav"
    _speech_like_wav(wav, duration=30.0, gaps=[(6.5, 7.5), (14.0, 15.0)])
    fixed = split_wav_into_chunks(wav)
    pause = split_wav_into_chunks(wav, pause_aware=True)
    assert fixed[0] == (0.0, 25.0)
    assert pause[0][1] < 10.0 and len(pause) > len(fixed)
    with pytest.raises(ValueError, match="overlap_seconds"):
        split_wav_into_chunks(wav, pause_aware=True, overlap_seconds=3.0)


class _OverlapEngine:
    """First chunk emits a segment the second chunk repeats via
    the 2 s overlap (same absolute start + text)."""

    def __init__(self):
        self.calls = 0

    def transcribe_file(self, audio_path, **kwargs):
        self.calls += 1
        if self.calls == 1:
            segs = [Segment(5.0, 6.0, "overlap words")]
        elif self.calls == 2:
            segs = [Segment(0.0, 1.0, "overlap words"),
                    Segment(3.0, 4.0, "new words")]
        else:
            segs = []
        return TranscriptionResult(
            segments=segs, model="tiny", audio_duration_seconds=7.0,
            wall_seconds=0.1)

    def unload(self):
        pass


def test_pause_chunking_process_file_dedup_and_timestamps(tmp_path):
    wav = tmp_path / "a.wav"
    _speech_like_wav(wav, duration=20.0, gaps=[(6.5, 7.5)])
    transcriber = ChunkedTranscriber(
        engine=_OverlapEngine(), pause_chunking=True)
    assert transcriber.overlap_seconds == 2.0
    chunks = transcriber.process_file(wav, work_dir=tmp_path / "work")
    assert chunks[0].end == pytest.approx(7.0)
    texts = [s.text for s in transcriber.segments]
    assert texts == ["overlap words", "new words"]  # dedup held
    starts = [s.start for s in transcriber.segments]
    assert starts == sorted(starts)
    assert all(0.0 <= s.start < s.end <= 20.0
               for s in transcriber.segments)
    assert transcriber.watermark_seconds == pytest.approx(20.0)


def test_pause_chunking_process_new_audio_watermark(tmp_path):
    wav = tmp_path / "a.wav"
    _speech_like_wav(wav, duration=20.0, gaps=[(6.5, 7.5), (13.0, 14.0)])
    transcriber = ChunkedTranscriber(
        engine=FakeEngine(), pause_chunking=True)
    chunks = transcriber.process_new_audio(wav, work_dir=tmp_path / "w")
    # Settled windows only; the tail waits for more audio/finish.
    assert chunks and chunks[0].end == pytest.approx(7.0)
    assert transcriber.watermark_seconds == chunks[-1].end
    assert transcriber.watermark_seconds < 20.0
    rest = transcriber.finish(wav, work_dir=tmp_path / "w")
    assert transcriber.watermark_seconds == pytest.approx(20.0)
    assert rest[-1].end == pytest.approx(20.0)


def test_pause_chunking_config_flag_roundtrip():
    from app.config import AppConfig, config_from_settings, settings_to_dict

    assert AppConfig().nearlive_pause_chunking in (True, False)
    on = AppConfig(nearlive_pause_chunking=True)
    assert config_from_settings(
        settings_to_dict(on)).nearlive_pause_chunking is True
    off = AppConfig(nearlive_pause_chunking=False)
    assert config_from_settings(
        settings_to_dict(off)).nearlive_pause_chunking is False


class _StitchEngine:
    """Chunk 2 re-emits chunk 1's sentence (shifted start, as the
    2 s overlap does with real Whisper) plus new words."""

    def __init__(self):
        self.calls = 0

    def transcribe_file(self, audio_path, **kwargs):
        self.calls += 1
        if self.calls == 1:
            segs = [Segment(4.0, 6.8, "and we have three items")]
        elif self.calls == 2:
            # Absolute 4.9-9.0: repeats the emitted tail, then new.
            segs = [Segment(0.0, 4.1,
                            "and we have three items on the agenda")]
        else:
            segs = []
        return TranscriptionResult(
            segments=segs, model="tiny", audio_duration_seconds=7.0,
            wall_seconds=0.1)

    def unload(self):
        pass


def test_pause_chunking_stitches_overlap_sentence(tmp_path):
    wav = tmp_path / "a.wav"
    _speech_like_wav(wav, duration=20.0, gaps=[(6.5, 7.5)])
    transcriber = ChunkedTranscriber(
        engine=_StitchEngine(), pause_chunking=True)
    transcriber.process_file(wav, work_dir=tmp_path / "work")
    texts = [s.text for s in transcriber.segments]
    assert texts == ["and we have three items", "on the agenda"]


def test_pause_chunking_stitches_fuzzy_overlap(tmp_path):
    class FuzzyEngine(_StitchEngine):
        def transcribe_file(self, audio_path, **kwargs):
            self.calls += 1
            if self.calls == 1:
                segs = [Segment(4.0, 6.8, "today is friday 7th november")]
            elif self.calls == 2:
                segs = [Segment(0.0, 4.1,
                                "today is friday the 7th of november "
                                "and we have")]
            else:
                segs = []
            return TranscriptionResult(
                segments=segs, model="tiny",
                audio_duration_seconds=7.0, wall_seconds=0.1)

    wav = tmp_path / "a.wav"
    _speech_like_wav(wav, duration=20.0, gaps=[(6.5, 7.5)])
    transcriber = ChunkedTranscriber(
        engine=FuzzyEngine(), pause_chunking=True)
    transcriber.process_file(wav, work_dir=tmp_path / "work")
    assert [s.text for s in transcriber.segments] == [
        "today is friday 7th november", "and we have"]
