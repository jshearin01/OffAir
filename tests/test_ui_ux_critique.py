"""UI/UX critique round (Dec 2026) — affordance and plain-language rules.

Tests for the fixes to the fresh-eyes critique (C1–C4, M1–M14,
m1–m8): empty-state guidance, disabled-until-selected actions,
destructive buttons that never look active empty, plain-language
labels with no leaked internals, and visible affordances. Qt-gated
tests run in the gui-shots venv, offscreen, like the other UI
suites.

Run the Qt half with::

    QT_QPA_PLATFORM=offscreen \\
      ~/workspace/meettrace-tryouts/gui-shots/.venv/bin/python \\
      -m pytest tests/test_ui_ux_critique.py -q
"""
from __future__ import annotations

import json
import os
from datetime import datetime, timedelta, timezone
from pathlib import Path

import pytest

from app.config import AppConfig

REPO = Path(__file__).resolve().parent.parent


# ------------------------------------------------------------ Qt-free -------
def test_danger_button_disabled_rule_in_both_themes():
    """C3: the disabled danger style exists in both themes' QSS.

    The bug was specificity: ``QPushButton#dangerButton`` beat the
    generic ``QPushButton:disabled`` rule, so disabled Delete/Stop
    buttons kept their red fill.
    """
    from app.ui.theme import DARK_QSS, LIGHT_QSS

    for qss in (LIGHT_QSS, DARK_QSS):
        assert "QPushButton#dangerButton:disabled" in qss


def test_humanize_speaker_labels_maps_known_and_unknown():
    """M6: SPEAKER_xx labels never reach the user as-is."""
    from app.storage.browser import humanize_speaker_labels

    names = {"SPEAKER_00": "Priya", "SPEAKER_01": "SPEAKER_01"}
    text = humanize_speaker_labels(
        "[00:01] SPEAKER_00: hello. SPEAKER_01: hi. SPEAKER_02: hey.",
        names)
    assert "Priya" in text
    assert "Speaker B" in text
    assert "Speaker C" in text
    assert "SPEAKER_" not in text


def test_status_text_uses_plain_language():
    """M1/M6: no jargon in the Library status line."""
    from app.storage.browser import SessionSummary

    root = Path("/tmp/ux-critique-nonexistent")
    summary = SessionSummary(session_id="x", path=root)
    assert summary.status_text == "Recorded — not transcribed yet"
    labelled = SessionSummary(
        session_id="x", path=root,
        has_transcript=True, has_diarization=True)
    assert labelled.status_text == (
        "Recorded · Transcribed · Speakers labelled")
    assert "Diarized" not in labelled.status_text


def test_variant_labels_are_plain_language():
    """M12: transcript-version names a stranger can understand."""
    from app.transcription.cleanup import TRANSCRIPT_VARIANT_LABELS

    assert TRANSCRIPT_VARIANT_LABELS == {
        "original": "Original (as spoken)",
        "cleaned": "Cleaned up",
        "enterprise": "Cleaned up with cloud AI",
    }
    # Keys are the stable contract; only labels changed.
    assert set(TRANSCRIPT_VARIANT_LABELS) == {
        "original", "cleaned", "enterprise"}


def test_speaker_letter_mapping():
    """m7/M6: SPEAKER_00 -> Speaker A, out of range passes through."""
    pytest.importorskip("PyQt6")
    from app.ui.main_window import _speaker_letter

    assert _speaker_letter("SPEAKER_00") == "Speaker A"
    assert _speaker_letter("SPEAKER_25") == "Speaker Z"
    assert _speaker_letter("weird") == "weird"


def test_draft_speaker_name_plain():
    """m7: draft lines never say Provisional or SPEAKER_xx."""
    pytest.importorskip("PyQt6")
    from app.ui.main_window import _draft_speaker_name

    assert _draft_speaker_name("Provisional") == "Unknown speaker"
    assert _draft_speaker_name(None) == "Unknown speaker"
    assert _draft_speaker_name("") == "Unknown speaker"
    assert _draft_speaker_name("SPEAKER_01") == "Speaker B"
    assert _draft_speaker_name("Priya") == "Priya"


# ------------------------------------------------------------ Qt-gated ------
@pytest.fixture(scope="module")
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


def _make_session(root: Path, name: str) -> Path:
    session = root / name
    session.mkdir(parents=True)
    metadata = {
        "session_id": name, "app_name": "Teams",
        "mode": "system-loopback-fallback", "status": "stopped",
        "start_time": "2026-11-07T10:00:00+00:00",
        "end_time": "2026-11-07T10:01:00+00:00",
        "duration_seconds": 61.3, "sample_rate": 48000, "channels": 1,
        "devices": {}, "warning": None, "files": {},
        "source": "teams", "source_detail": "Teams",
    }
    (session / "metadata.json").write_text(
        json.dumps(metadata), encoding="utf-8")
    (session / "transcript.json").write_text(json.dumps({
        "model": "base", "segments": [
            {"start": 0.0, "end": 5.0, "text": "Hello everyone.",
             "speaker": "SPEAKER_00"},
        ]}, indent=2), encoding="utf-8")
    return session


def _make_window(qapp, tmp_path, **config_kwargs):
    from app.ui.main_window import create_main_window

    win = create_main_window(
        AppConfig(output_root=tmp_path, **config_kwargs),
        schedules_path=tmp_path / "schedules.json")
    win.show()
    qapp.processEvents()
    return win


def test_empty_app_picker_shows_guidance_and_refresh(qapp, tmp_path,
                                                      monkeypatch):
    """C1: with no app playing sound, the picker says what to do."""
    import app.ui.main_window as mw

    monkeypatch.setattr(mw, "list_audio_sessions", lambda: [])
    win = _make_window(qapp, tmp_path)
    try:
        win._refresh_app_picker()
        qapp.processEvents()
        assert win.app_picker_hint_label.isVisible()
        hint = win.app_picker_hint_label.text()
        assert "meeting" in hint.lower()
        assert "Record" in hint
        assert win.app_picker_refresh_btn.isVisible()
        # Refresh with no sessions is a no-op, not a crash.
        win.app_picker_refresh_btn.click()
        qapp.processEvents()
        assert win.app_picker_hint_label.isVisible()
    finally:
        win.close()


def test_header_has_one_search_entry_and_no_settings_button(qapp, tmp_path):
    """M2: Settings lives only in the nav; search is named by job."""
    win = _make_window(qapp, tmp_path)
    try:
        assert win.browser_btn.text() == "Search transcripts"
        assert not win.settings_btn.isVisible()
        assert win.settings_btn.isHidden()
    finally:
        win.close()


def test_nav_tooltips_explain_each_view(qapp, tmp_path):
    """m6: every nav row says what its view is for."""
    win = _make_window(qapp, tmp_path)
    try:
        tips = {win.nav_list.item(i).text(): win.nav_list.item(i).toolTip()
                for i in range(win.nav_list.count())}
        assert "open recording" in tips["Session"].lower()
        assert all(tips.values()), tips
        order = [win.nav_list.item(i).text()
                 for i in range(win.nav_list.count())]
        assert order[-1] == "MCP setup"
        assert order[-2] == "Help"
    finally:
        win.close()


def test_header_timer_hidden_off_record_when_idle(qapp, tmp_path):
    """m1: the recording timer does not follow the user around."""
    win = _make_window(qapp, tmp_path)
    try:
        win.show_view("Calendar")
        qapp.processEvents()
        assert not win.elapsed_label.isVisible()
        win.show_view("Record")
        qapp.processEvents()
        assert win.elapsed_label.isVisible()
        assert win.status_label.text() == "Ready to record."
    finally:
        win.close()


def test_footer_shows_no_folder_name(qapp, tmp_path):
    """m2/M8: the footer names the recording, never its folder."""
    session = _make_session(tmp_path, "2026-11-07_10-00-00_teams")
    win = _make_window(qapp, tmp_path)
    try:
        win.load_session(session)
        qapp.processEvents()
        assert session.name not in win.statusBar().currentMessage()
        assert str(tmp_path) not in win.statusBar().currentMessage()
        assert "Teams recording" in win.statusBar().currentMessage()
    finally:
        win.close()


def test_schedule_rows_show_status(qapp, tmp_path, monkeypatch):
    """M14: status is visible in the row, not only on selection."""
    from app.storage.schedules import create_schedule

    store = tmp_path / "schedules.json"
    when = datetime.now(timezone.utc) + timedelta(hours=2)
    create_schedule(when, "ms-teams.exe", subject="Standup",
                    created_by="mcp", path=store)
    win = _make_window(qapp, tmp_path)
    try:
        win.show_view("Schedules")
        qapp.processEvents()
        assert win.schedule_list.count() == 1
        row = win.schedule_list.item(0).text()
        assert row.startswith("Upcoming · ")
        assert "Standup" in row
        # The selection hint is present under the list.
        assert "Select a scheduled recording" in (
            win.schedule_selection_hint_label.text())
        # The date control shows the year.
        assert "yyyy" in win.schedule_datetime.displayFormat()
    finally:
        win.close()


def test_calendar_first_week_has_placeholder_cells(qapp, tmp_path):
    """M9: December 2026 opens with a blank cell before the 1st."""
    from PyQt6.QtWidgets import QFrame

    _make_session(tmp_path, "2026-12-03_10-00-00_teams")
    win = _make_window(qapp, tmp_path)
    try:
        win.show_view("Calendar")
        qapp.processEvents()
        cal = win.calendar_widget
        cal.set_month(2026, 12)
        qapp.processEvents()
        # 7 headers + 35 day/blank cells for a 5-week month.
        assert cal._grid.count() == 42
        first_cell = cal._grid.itemAtPosition(1, 0).widget()
        assert isinstance(first_cell, QFrame)
        from PyQt6.QtWidgets import QLabel
        assert not first_cell.findChildren(QLabel)
    finally:
        win.close()


def test_people_rows_have_no_backend_and_pluralize(qapp, tmp_path):
    """M10: rows name the person and their samples, nothing else."""
    import numpy as np
    from app.speakers.database import SpeakerDatabase

    win = _make_window(qapp, tmp_path)
    try:
        db = SpeakerDatabase(win._speakers_db_path())
        try:
            db.add_embedding(
                "Priya", np.array([1.0, 0.0, 0.0], dtype=np.float32),
                backend="onnx-ecapa-v1", source_session="s",
                source_label="SPEAKER_00")
        finally:
            db.close()
        win._refresh_known_speakers()
        qapp.processEvents()
        assert win.known_speakers_list.count() == 1
        row = win.known_speakers_list.item(0).text()
        assert "Priya" in row
        assert "1 voice sample" in row
        assert "onnx" not in row
        assert "backend" not in row.lower()
    finally:
        win.close()


def test_suggestion_rows_are_plain_language(qapp, tmp_path):
    """M6/C4: no confidence numbers, scores, or backend names."""
    session = _make_session(tmp_path, "2026-11-07_10-00-00_teams")
    win = _make_window(qapp, tmp_path)
    try:
        win.load_session(session)
        win._render_suggestion_dicts([
            {"label": "SPEAKER_00", "suggested_name": "Priya",
             "confidence": 0.92, "best_name": "Priya",
             "best_score": 0.92, "margin": 0.3,
             "backend": "onnx-ecapa-v1", "ambiguous": False},
            {"label": "SPEAKER_01", "suggested_name": "Marcus",
             "confidence": 0.4, "best_name": "Marcus",
             "best_score": 0.4, "margin": 0.05,
             "backend": "fallback", "ambiguous": True},
        ])
        qapp.processEvents()
        rows = [win.suggestions_list.item(i).text()
                for i in range(win.suggestions_list.count())]
        assert rows[0] == "Speaker A: Priya (likely match)"
        assert rows[1] == "Speaker B: not sure — closest match is Marcus"
        for row in rows:
            assert "confidence" not in row
            assert "SPEAKER_" not in row
            assert "onnx" not in row and "fallback" not in row
        # The status line gives the next action + count.
        assert "2 suggestions" in win.suggestion_status_label.text()
        assert "Suggest speakers" in win.suggestion_status_label.text()
    finally:
        win.close()


def test_enterprise_cancel_hidden_when_idle(qapp, tmp_path):
    """m6: no greyed Cancel beside the cloud-AI button at rest."""
    win = _make_window(qapp, tmp_path)
    try:
        assert not win.enterprise_cancel_btn.isVisible()
        assert win.reclean_btn.text() == "Clean up transcript"
        assert win.polish_btn.text() == "Polish with on-device AI"
    finally:
        win.close()


def test_dictation_hint_visible_when_off(qapp, tmp_path):
    """M3: dictation is explained even when the toggle is off."""
    win = _make_window(qapp, tmp_path)
    try:
        assert not win.dictation_btn.isChecked()
        assert win.dictation_note_label.isVisible()
        assert "only your microphone" in win.dictation_note_label.text()
    finally:
        win.close()


def test_live_model_line_has_no_model_names(qapp, tmp_path):
    """M1/m7: the draft line never names a model."""
    session = _make_session(tmp_path, "2026-11-07_10-00-00_teams")
    win = _make_window(qapp, tmp_path)
    try:
        win.load_session(session)
        win._refresh_live_model_label()
        qapp.processEvents()
        text = win.live_model_label.text()
        assert "Whisper" not in text
        assert "Sherpa" not in text
        assert "sherpa" not in text.lower()
    finally:
        win.close()


def test_source_detail_not_duplicated(qapp, tmp_path):
    """m6: a detail identical to the source shows as an empty field."""
    session = _make_session(tmp_path, "2026-11-07_10-00-00_teams")
    win = _make_window(qapp, tmp_path)
    try:
        win.load_session(session)
        qapp.processEvents()
        assert win.session_source_detail_edit.text() == ""
    finally:
        win.close()
