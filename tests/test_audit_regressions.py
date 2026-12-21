"""Regression tests for bugs uncovered during the codebase & UI audit."""
from __future__ import annotations

import json
import os
import threading
import wave
from pathlib import Path

import numpy as np
import pytest

from app.audio.auto_detect import MeetingWatcher
from app.audio.capture import _StreamingResampler
from app.config import AppConfig, config_from_settings
from app.nearlive.chunker import compute_chunk_windows
from app.speakers.embeddings import _mel_filterbank, _mfcc_stats, _select_windows
from app.storage.browser import bm25_search_sessions
from app.storage.semantic_search import SemanticSearchIndex
from app.storage.sessions import update_metadata


# ------------------------------------------------------------ config fixes ---
def test_config_from_settings_coerces_string_booleans_and_rejects_bad_numbers():
    cfg = config_from_settings({
        "auto_detect_teams": "false",
        "use_gpu": "0",
        "preroll_enabled": "no",
        "enterprise_cleanup_enabled": "off",
        "preroll_seconds": True,  # bool must not be accepted as int
        "audio_retention_hours": float("nan"),
        "disk_warning_threshold_bytes": float("inf"),
    })
    assert cfg.auto_detect_teams is False
    assert cfg.use_gpu is False
    assert cfg.preroll_enabled is False
    assert cfg.enterprise_cleanup_enabled is False
    assert cfg.preroll_seconds == AppConfig().preroll_seconds
    assert cfg.audio_retention_hours == AppConfig().audio_retention_hours
    assert cfg.disk_warning_threshold_bytes == AppConfig().disk_warning_threshold_bytes


# ------------------------------------------------------------ search fixes ---
def test_bm25_single_word_quoted_query_matches(tmp_path):
    session = tmp_path / "2026-11-07_10-00-00_teams"
    session.mkdir()
    (session / "metadata.json").write_text(
        json.dumps({"start_time": "2026-11-07T10:00:00+00:00",
                    "source": "teams", "status": "transcribed"}),
        encoding="utf-8",
    )
    (session / "transcript.json").write_text(
        json.dumps({"segments": [
            {"start": 0.0, "end": 5.0, "speaker": "Alice",
             "text": "Let us review the quarterly budget today."}
        ]}),
        encoding="utf-8",
    )
    hits = bm25_search_sessions(tmp_path, '"budget"')
    assert len(hits) == 1
    assert hits[0].session_id == session.name


def test_semantic_find_text_chunk_escapes_sql_wildcards(tmp_path):
    class _StubEmbedder:
        def embed(self, texts):
            return np.ones((len(texts), 4), dtype=np.float32) * 0.5

        def embed_one(self, text):
            return np.ones(4, dtype=np.float32) * 0.5

    session = tmp_path / "2026-11-07_10-00-00_teams"
    session.mkdir()
    (session / "transcript.json").write_text(
        json.dumps({"segments": [
            {"start": 0.0, "end": 5.0, "speaker": "Alice",
             "text": "Target is 1000 units for alphaXbeta."},
            {"start": 5.0, "end": 10.0, "speaker": "Bob",
             "text": "We hit 100% on alpha_beta."},
        ]}),
        encoding="utf-8",
    )
    with SemanticSearchIndex(tmp_path, embedder=_StubEmbedder()) as idx:
        idx.index_session(session)
        pct_hit = idx.find_text_chunk(session.name, "100%")
        assert pct_hit is not None
        assert "100%" in pct_hit.text
        under_hit = idx.find_text_chunk(session.name, "alpha_beta")
        assert under_hit is not None
        assert "alpha_beta" in under_hit.text
        assert idx.find_text_chunk(session.name, "1000%") is None


# --------------------------------------------------------- audio / ML fixes --
def test_streaming_resampler_preserves_phase_and_length_48k_to_16k():
    resampler = _StreamingResampler(48000, 16000)
    t = np.arange(48000, dtype=np.float64) / 48000.0
    sine_48k = np.round(16000.0 * np.sin(2 * np.pi * 440.0 * t)).astype(np.int16)
    out_chunks = []
    for i in range(0, len(sine_48k), 1600):
        out_chunks.append(resampler.push(sine_48k[i:i + 1600]))
    out = np.concatenate(out_chunks)
    assert abs(len(out) - 16000) <= 2
    t_16k = np.arange(len(out), dtype=np.float64) / 16000.0
    expected = 16000.0 * np.sin(2 * np.pi * 440.0 * t_16k)
    corr = float(np.corrcoef(out[1000:-1000].astype(np.float64),
                             expected[1000:-1000])[0, 1])
    assert corr > 0.99


def test_meeting_watcher_callback_does_not_deadlock_on_reentrant_calls():
    from app.audio.auto_detect import SessionSnapshot

    started = threading.Event()
    reentrant_ok = threading.Event()
    watcher_box: list[MeetingWatcher] = []
    now_box = [0.0]

    def _on_start():
        started.set()
        w = watcher_box[0]
        _ = w.is_running
        w.notify_manual_stop()
        reentrant_ok.set()

    active = SessionSnapshot(
        process_running=True, session_state="active", peak=0.25, mic_claimed=True)
    watcher = MeetingWatcher(
        process_names=["ms-teams.exe"],
        on_meeting_started=_on_start,
        on_meeting_ended=lambda: None,
        poll_interval=0.05,
        sustain_seconds=5.0,
        probe=lambda: active,
        clock=lambda: now_box[0],
    )
    watcher_box.append(watcher)
    watcher.poll_once()
    now_box[0] = 6.0
    watcher.poll_once()
    assert started.is_set()
    assert reentrant_ok.is_set()


def test_speaker_embeddings_edge_cases():
    samples = np.ones(16000 * 5, dtype=np.float32) * 0.1
    # Explicit empty window list must NOT fall back to the first 60s
    assert _select_windows(samples, 16000, []).size == 0
    # None selects from the start as expected
    assert _select_windows(samples, 16000, None).size == 16000 * 5
    # Low sample rate clamps fmax to Nyquist without crashing
    fb = _mel_filterbank(n_fft=512, sample_rate=8000, fmax=7600.0)
    assert fb.shape[1] == 257
    # Short audio shorter than n_fft zero-pads cleanly
    vec = _mfcc_stats(np.ones(100, dtype=np.float32) * 0.05, 16000)
    assert vec.ndim == 1 and np.all(np.isfinite(vec))


def test_compute_chunk_windows_basic():
    windows = compute_chunk_windows(45.0, chunk_seconds=20.0, overlap_seconds=2.0)
    assert windows[0] == (0.0, 20.0)
    assert windows[-1][1] == 45.0
    assert all(b > a for a, b in windows)


# --------------------------------------------------------------- UI fixes ---
@pytest.fixture
def qapp():
    pytest.importorskip("PyQt6")
    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    os.environ.setdefault("XDG_RUNTIME_DIR", "/tmp/offair-demo/runtime")
    Path("/tmp/offair-demo/runtime").mkdir(parents=True, exist_ok=True)
    from PyQt6.QtWidgets import QApplication
    app = QApplication.instance()
    if app is None:
        app = QApplication([])
    yield app


def _write_wav(path: Path, seconds: int = 5) -> None:
    sr = 16000
    data = np.zeros(sr * seconds, dtype=np.int16)
    with wave.open(str(path), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sr)
        wf.writeframes(data.tobytes())


def _make_populated_session(root: Path, sid: str = "2026-11-07_10-00-00_teams",
                            *, pinned: bool = False) -> Path:
    session = root / sid
    session.mkdir(parents=True, exist_ok=True)
    (session / "metadata.json").write_text(
        json.dumps({
            "start_time": "2026-11-07T10:00:00+00:00",
            "duration_seconds": 30.0,
            "source": "teams",
            "status": "transcribed",
            "pinned": pinned,
        }),
        encoding="utf-8",
    )
    (session / "transcript.json").write_text(
        json.dumps({"segments": [
            {"start": 0.0, "end": 5.0, "speaker": "Alice",
             "text": "Budget review starts now."},
            {"start": 6.0, "end": 12.0, "speaker": "Bob",
             "text": "Agreed on the timeline."},
        ]}),
        encoding="utf-8",
    )
    _write_wav(session / "combined.wav", seconds=15)
    return session


def test_settings_dialog_preserves_unedited_config_fields(qapp, tmp_path):
    from app.ui.settings_dialog import SettingsDialog

    cfg = AppConfig(
        output_root=tmp_path,
        preroll_enabled=True,
        preroll_seconds=30,
        enterprise_cleanup_enabled=True,
        disk_warning_threshold_bytes=2 * 1024 ** 3,
    )
    dlg = SettingsDialog(cfg)
    try:
        out = dlg.config_from_dialog()
        assert out.preroll_enabled is True
        assert out.preroll_seconds == 30
        assert out.enterprise_cleanup_enabled is True
        assert out.disk_warning_threshold_bytes == 2 * 1024 ** 3
    finally:
        dlg.close()


def test_person_rename_button_matches_speaker_by_user_role(qapp, tmp_path):
    from app.speakers.database import SpeakerDatabase
    from app.ui.main_window import create_main_window

    session = _make_populated_session(tmp_path)
    win = create_main_window(AppConfig(output_root=tmp_path))
    try:
        db = SpeakerDatabase(win._speakers_db_path())
        try:
            db.add_embedding("Alice", np.array([1.0, 0.0, 0.0], dtype=np.float32),
                             backend="test", source_session=session.name,
                             source_label="SPEAKER_00")
        finally:
            db.close()
        win.load_session(session)
        win._refresh_known_speakers()
        # Previously broken because item text is "Alice · 1 sample", not "Alice"
        win._rename_known_speaker_named("Alice")
        assert win.rename_label_combo.currentText() == "Alice"
        assert "Renaming Alice" in win.status_label.text()
    finally:
        win.close()


def test_schedules_deduplicates_apps_and_clears_subject_on_add(qapp, tmp_path):
    from PyQt6.QtCore import QDateTime
    from app.ui.main_window import create_main_window

    win = create_main_window(AppConfig(output_root=tmp_path))
    try:
        win._refresh_schedule_app_combo()
        texts = [win.schedule_app_combo.itemText(i)
                 for i in range(win.schedule_app_combo.count())]
        # No duplicate "Microsoft Teams — not running" entries
        assert len(texts) == len(set(texts))
        win.schedule_datetime.setDateTime(
            QDateTime.currentDateTime().addSecs(3600))
        win.schedule_subject_edit.setText("Sprint planning")
        win._on_schedule_add()
        assert win.schedule_subject_edit.text() == ""
    finally:
        win.close()


def test_search_dialog_single_star_and_opens_session_view(qapp, tmp_path):
    from app.ui.browser import create_browser
    from app.ui.main_window import VIEW_NAMES, create_main_window

    _make_populated_session(tmp_path, pinned=True)
    win = create_main_window(AppConfig(output_root=tmp_path))
    try:
        win.show_view("Record")
        dlg = create_browser(win.config, parent=win)
        try:
            assert dlg.session_list.count() == 1
            row_text = dlg.session_list.item(0).text()
            assert "★" in row_text
            assert "★ ★" not in row_text
            dlg.session_list.setCurrentRow(0)
            dlg._on_open_in_main_window()
            assert VIEW_NAMES[win.tabs.currentIndex()] == "Session"
        finally:
            dlg.close()
    finally:
        win.close()


def test_session_disk_line_never_retention_copy_playback_and_delete_bookmark(
        qapp, tmp_path):
    from PyQt6.QtWidgets import QApplication
    from app.storage.bookmarks import add_bookmark, list_bookmarks
    from app.ui.main_window import create_main_window

    session = _make_populated_session(tmp_path)
    add_bookmark(session, 3.0, label="Key decision")
    cfg = AppConfig(output_root=tmp_path, audio_retention_hours=None)
    win = create_main_window(cfg)
    try:
        # Must not crash when audio_retention_hours is None
        win._refresh_disk_line()
        assert win.disk_status_label.text() != ""

        win.load_session(session)
        # Copy transcript button
        win._on_copy_transcript()
        clip = QApplication.clipboard().text()
        assert "Budget review starts now." in clip

        # Bookmark click with end=None must not raise TypeError
        class _FakePlayer:
            def __init__(self):
                self.played = False
                self.pos = None

            def setSource(self, _url):
                pass

            def setPosition(self, ms):
                self.pos = ms

            def play(self):
                self.played = True

            def stop(self):
                self.played = False

        fake = _FakePlayer()
        win._player = fake
        win._play_audio(session / "combined.wav", 3.0, None)
        assert fake.played is True
        assert fake.pos == 3000
        assert win.stop_playback_btn.isEnabled()
        win._stop_playback()
        assert fake.played is False
        assert not win.stop_playback_btn.isEnabled()

        # Delete bookmark button removes bookmark from disk and UI
        assert win.bookmarks_list.count() == 1
        win.bookmarks_list.setCurrentRow(0)
        win._update_delete_bookmark_button()
        assert win.delete_bookmark_btn.isEnabled()
        win._on_delete_bookmark_button()
        assert list_bookmarks(session) == []
    finally:
        win.close()
