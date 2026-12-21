"""Session view — modern 2-column studio workspace for an open recording.

Top bar card: session selector, recording source + detail, Outlook link.
Left primary stage (~64%): interactive studio waveform, transcript version
& cleanup toolbar (two compact rows), Copy transcript, Stop playback, and
modern speaker-segmented transcript feed (:class:`TranscriptRowDelegate`).
Right inspector rail (~36%, scrollable): Bookmarks card, Speakers & Rename
card, and Processing & Export card — eliminating giant vertical walls and
legacy ``QGroupBox`` borders.
"""
from __future__ import annotations

from app.ui.level_meter import QT_AVAILABLE

if QT_AVAILABLE:
    from PyQt6.QtCore import Qt
    from PyQt6.QtWidgets import (
        QFrame,
        QHBoxLayout,
        QLabel,
        QScrollArea,
        QVBoxLayout,
        QWidget,
    )
    from app.ui.widgets import SectionCard, TranscriptRowDelegate


def build_session_view(win) -> QWidget:
    """Build the modern 2-column Studio Session workspace."""
    page = QWidget()
    root = QVBoxLayout(page)
    root.setContentsMargins(0, 0, 0, 0)
    root.setSpacing(12)

    # Empty-state banner (hidden once a session is loaded)
    win.session_empty_label = QLabel(
        "No session loaded — record a meeting, or open one from the Library.")
    win.session_empty_label.setObjectName("hint")
    win.session_empty_label.setWordWrap(True)
    root.addWidget(win.session_empty_label)

    # Top compact session metadata & selector bar
    meta_card = QFrame()
    meta_card.setObjectName("card")
    meta_layout = QVBoxLayout(meta_card)
    meta_layout.setContentsMargins(16, 12, 16, 12)
    meta_layout.setSpacing(8)

    top_row = QHBoxLayout()
    top_row.setSpacing(10)
    chooser_label = QLabel("Recording:")
    chooser_label.setObjectName("fieldLabel")
    top_row.addWidget(chooser_label)
    top_row.addWidget(win.session_combo, 1)
    top_row.addWidget(win.calendar_event_label)
    top_row.addWidget(win.open_outlook_btn)
    meta_layout.addLayout(top_row)

    source_row = QHBoxLayout()
    source_row.setSpacing(10)
    source_label = QLabel("Source:")
    source_label.setObjectName("fieldLabel")
    source_row.addWidget(source_label)
    source_row.addWidget(win.session_source_combo)
    win.session_source_detail_edit.setMinimumWidth(160)
    source_row.addWidget(win.session_source_detail_edit, 1)
    meta_layout.addLayout(source_row)

    meta_layout.addWidget(win.loaded_session_label)
    meta_layout.addWidget(win.session_dictation_note_label)
    root.addWidget(meta_card)

    # Main 2-column workspace: Left (Transcript + Waveform) | Right (Inspector)
    workspace = QHBoxLayout()
    workspace.setSpacing(14)

    # --- LEFT PRIMARY STAGE ---
    stage_card = QFrame()
    stage_card.setObjectName("card")
    stage = QVBoxLayout(stage_card)
    stage.setContentsMargins(18, 14, 18, 14)
    stage.setSpacing(10)

    stage_head = QHBoxLayout()
    stage_head.setSpacing(8)
    transcript_title = QLabel("Transcript")
    transcript_title.setObjectName("cardTitle")
    stage_head.addWidget(transcript_title)
    stage_head.addWidget(win.transcript_view_combo, 1)
    stage_head.addWidget(win.copy_transcript_btn)
    stage_head.addWidget(win.stop_playback_btn)
    stage.addLayout(stage_head)

    # Studio waveform
    stage.addWidget(win.waveform_widget)

    # Cleanup actions split across two tidy rows so nothing clips at 1280x800
    cleanup_row_1 = QHBoxLayout()
    cleanup_row_1.setSpacing(8)
    cleanup_row_1.addWidget(win.reclean_btn)
    cleanup_row_1.addWidget(win.polish_btn)
    cleanup_row_1.addStretch(1)
    stage.addLayout(cleanup_row_1)

    cleanup_row_2 = QHBoxLayout()
    cleanup_row_2.setSpacing(8)
    cleanup_row_2.addWidget(win.enterprise_btn)
    cleanup_row_2.addWidget(win.enterprise_cancel_btn)
    cleanup_row_2.addStretch(1)
    stage.addLayout(cleanup_row_2)

    # Modern transcript segment feed
    win._transcript_delegate = TranscriptRowDelegate(win.segments_list)
    win.segments_list.setObjectName("embeddedList")
    win.segments_list.setItemDelegate(win._transcript_delegate)
    win.segments_list.setMouseTracking(True)
    win.segments_list.setMinimumHeight(200)
    stage.addWidget(win.segments_list, 1)
    stage.addWidget(win.cleanup_label)

    workspace.addWidget(stage_card, 3)

    # --- RIGHT INSPECTOR RAIL (scrollable) ---
    inspector_content = QWidget()
    inspector = QVBoxLayout(inspector_content)
    inspector.setContentsMargins(0, 0, 4, 12)
    inspector.setSpacing(12)

    # 1. Bookmarks card
    bm_card = SectionCard("Bookmarks")
    win.bookmarks_list.setWordWrap(True)
    win.bookmarks_list.setHorizontalScrollBarPolicy(
        Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
    win.bookmarks_list.setMinimumHeight(88)
    win.bookmarks_list.setMaximumHeight(130)
    bm_card.body_layout.addWidget(win.bookmarks_list)
    bm_card.body_layout.addWidget(win.add_bookmark_btn)
    bm_card.body_layout.addWidget(win.delete_bookmark_btn)
    inspector.addWidget(bm_card)

    # 2. Speakers & Rename card
    spk_card = SectionCard("Speakers")
    spk_card.body_layout.addWidget(win.suggest_btn)
    win.suggestions_list.setWordWrap(True)
    win.suggestions_list.setHorizontalScrollBarPolicy(
        Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
    win.suggestions_list.setMinimumHeight(80)
    win.suggestions_list.setMaximumHeight(130)
    spk_card.body_layout.addWidget(win.suggestions_list)
    spk_card.body_layout.addWidget(win.suggestion_status_label)
    spk_card.body_layout.addWidget(win.play_suggestion_btn)
    spk_card.body_layout.addWidget(win.confirm_btn)
    spk_card.body_layout.addWidget(win.correct_btn)
    sugg_hint = QLabel("Correct uses the name in the rename panel below.")
    sugg_hint.setObjectName("hint")
    sugg_hint.setWordWrap(True)
    spk_card.body_layout.addWidget(sugg_hint)

    spk_div = QFrame()
    spk_div.setObjectName("divider")
    spk_card.body_layout.addWidget(spk_div)

    from PyQt6.QtWidgets import QComboBox

    for _combo in (
        win.rename_label_combo,
        win.model_combo,
        win.diarize_mode_combo,
    ):
        _combo.setSizeAdjustPolicy(
            QComboBox.SizeAdjustPolicy.AdjustToMinimumContentsLengthWithIcon)
        _combo.setMinimumContentsLength(12)

    win.min_speakers_edit.setMinimumWidth(0)
    win.max_speakers_edit.setMinimumWidth(0)

    rename_title = QLabel("Rename speaker")
    rename_title.setObjectName("fieldLabel")
    spk_card.body_layout.addWidget(rename_title)
    spk_card.body_layout.addWidget(win.rename_label_combo)
    spk_card.body_layout.addWidget(win.rename_name_edit)
    spk_card.body_layout.addWidget(win.rename_btn)
    inspector.addWidget(spk_card)

    # 3. Export & AI summary card
    export_card = SectionCard("Export & local AI")
    export_card.body_layout.addWidget(win.export_btn)
    export_card.body_layout.addWidget(win.export_label)
    export_card.body_layout.addWidget(win.summarize_btn)
    export_card.body_layout.addWidget(win.summarize_label)
    inspector.addWidget(export_card)

    # 4. Re-process card (Transcription & Diarization)
    proc_card = SectionCard("Re-process recording")
    model_label = QLabel("Whisper model (CPU, int8):")
    model_label.setObjectName("fieldLabel")
    proc_card.body_layout.addWidget(model_label)
    proc_card.body_layout.addWidget(win.model_combo)
    t_row = QHBoxLayout()
    t_row.setSpacing(6)
    t_row.addWidget(win.transcribe_btn, 1)
    t_row.addWidget(win.cancel_transcribe_btn)
    proc_card.body_layout.addLayout(t_row)
    proc_card.body_layout.addWidget(win.transcribe_progress)
    proc_card.body_layout.addWidget(win.transcribe_label)

    proc_div = QFrame()
    proc_div.setObjectName("divider")
    proc_card.body_layout.addWidget(proc_div)

    diarize_label = QLabel("Speaker labelling mode:")
    diarize_label.setObjectName("fieldLabel")
    proc_card.body_layout.addWidget(diarize_label)
    proc_card.body_layout.addWidget(win.diarize_mode_combo)
    proc_card.body_layout.addWidget(win.diarize_warning_label)
    proc_card.body_layout.addWidget(win.sherpa_status_label)
    proc_card.body_layout.addWidget(win.hf_token_edit)
    sp_hint_row = QHBoxLayout()
    sp_hint_row.setSpacing(6)
    sp_hint_row.addWidget(win.min_speakers_edit, 1)
    sp_hint_row.addWidget(win.max_speakers_edit, 1)
    proc_card.body_layout.addLayout(sp_hint_row)
    proc_card.body_layout.addWidget(win.diarize_btn)
    proc_card.body_layout.addWidget(win.diarize_progress)
    proc_card.body_layout.addWidget(win.diarize_label)
    inspector.addWidget(proc_card)
    inspector.addStretch(1)

    scroll = QScrollArea()
    scroll.setWidgetResizable(True)
    scroll.setHorizontalScrollBarPolicy(
        Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
    scroll.setFixedWidth(364)
    scroll.setWidget(inspector_content)
    win._session_scroll = scroll
    workspace.addWidget(scroll)

    root.addLayout(workspace, 1)
    return page
