"""Settings view — modern elevated SectionCards + ToggleSwitch controls."""
from __future__ import annotations

from app.config import PREROLL_CONSENT_NOTE
from app.ui.level_meter import QT_AVAILABLE

if QT_AVAILABLE:
    from PyQt6.QtCore import QSize
    from PyQt6.QtWidgets import (
        QComboBox,
        QFormLayout,
        QFrame,
        QHBoxLayout,
        QLabel,
        QPushButton,
        QScrollArea,
        QSpinBox,
        QVBoxLayout,
        QWidget,
    )
    from app.ui.widgets import SectionCard, ToggleSwitch

    class _HintLabel(QLabel):
        """Word-wrapped hint text that refuses to be clipped."""

        def minimumSizeHint(self) -> QSize:  # noqa: N802 - Qt name
            hint = super().minimumSizeHint()
            if self.wordWrap():
                width = max(self.width(), 560)
                hint.setHeight(max(hint.height(),
                                   self.heightForWidth(width)))
            return hint


def build_settings_view(win) -> QWidget:
    """Build the modernized Settings page."""
    page = QWidget()
    layout = QVBoxLayout(page)
    layout.setContentsMargins(0, 0, 0, 0)
    layout.setSpacing(12)

    # 1. Appearance card
    appearance_card = SectionCard(
        "Appearance",
        subtitle="Switch between Alabaster (light) and Obsidian (dark) themes live.",
    )
    win.dark_mode_check = ToggleSwitch("Dark mode")
    win.dark_mode_check.setToolTip(
        "Switch between the light and dark themes. Applies immediately and is saved.")
    win.dark_mode_check.toggled.connect(win._on_dark_mode_toggled)
    appearance_card.body_layout.addWidget(win.dark_mode_check)

    # 2. Recording devices card
    devices_card = SectionCard(
        "Recording devices",
        subtitle="Audio inputs for this session launch (read when Record starts).",
    )
    devices_form = QFormLayout()
    devices_form.setContentsMargins(0, 0, 0, 0)
    devices_form.setSpacing(10)
    devices_form.addRow("Microphone:", win.mic_combo)
    devices_form.addRow("System audio (loopback):", win.loopback_combo)
    devices_card.body_layout.addLayout(devices_form)

    devices_hint = QLabel(
        "Pick devices for this launch — the choice is not saved, "
        "so pick again next time you open OffAir. If you pick "
        "nothing, the defaults are used.")
    devices_hint.setObjectName("hint")
    devices_hint.setWordWrap(True)
    win.devices_hint = devices_hint
    devices_card.body_layout.addWidget(devices_hint)

    dev_btn_row = QHBoxLayout()
    dev_btn_row.addWidget(win.refresh_btn)
    dev_btn_row.addStretch(1)
    devices_card.body_layout.addLayout(dev_btn_row)

    # 3. Pre-roll & cleanup card
    advanced_card = SectionCard(
        "Pre-roll & cleanup",
        subtitle="Optional capture buffering and transcript refinement stages.",
    )
    win.preroll_check = ToggleSwitch(
        "Pre-roll: capture audio before Record is pressed")
    win.preroll_check.setToolTip(
        "When on, OffAir keeps the last few seconds of audio in "
        "memory before you press Record, and adds them to the "
        "start of the recording.")
    win.preroll_check.toggled.connect(win._on_preroll_toggled)
    advanced_card.body_layout.addWidget(win.preroll_check)

    preroll_row = QHBoxLayout()
    preroll_row.setSpacing(10)
    preroll_label = QLabel("Pre-roll seconds (10–120):")
    preroll_label.setObjectName("fieldLabel")
    preroll_row.addWidget(preroll_label)
    win.preroll_seconds_spin = QSpinBox()
    win.preroll_seconds_spin.setRange(10, 120)
    win.preroll_seconds_spin.setSingleStep(5)
    win.preroll_seconds_spin.setValue(30)
    preroll_row.addWidget(win.preroll_seconds_spin)
    preroll_row.addStretch(1)
    advanced_card.body_layout.addLayout(preroll_row)

    win.preroll_consent_label = _HintLabel(PREROLL_CONSENT_NOTE)
    win.preroll_consent_label.setObjectName("hint")
    win.preroll_consent_label.setWordWrap(True)
    advanced_card.body_layout.addWidget(win.preroll_consent_label)

    div1 = QFrame()
    div1.setObjectName("divider")
    advanced_card.body_layout.addWidget(div1)

    win.enterprise_check = ToggleSwitch(
        "Enterprise cleanup: clean transcripts with Claude Code CLI (text only leaves machine)")
    win.enterprise_check.setToolTip(
        "Off by default. When on, the Session view can send "
        "transcript TEXT ONLY to the Claude Code CLI (`claude "
        "-p`) for cleanup. Audio never leaves this machine.")
    advanced_card.body_layout.addWidget(win.enterprise_check)

    enterprise_hint = _HintLabel(
        "Enterprise cleanup needs the Claude Code CLI installed "
        "and on PATH. The as-spoken transcript is never changed; "
        "the result is a separate, clearly labelled version.")
    enterprise_hint.setObjectName("hint")
    enterprise_hint.setWordWrap(True)
    advanced_card.body_layout.addWidget(enterprise_hint)

    div2 = QFrame()
    div2.setObjectName("divider")
    advanced_card.body_layout.addWidget(div2)

    win.tinyfix_check = ToggleSwitch(
        "tinyfix: fix real words in the wrong place (“form” → “from”, “their” → “there”)")
    win.tinyfix_check.setToolTip(
        "Off by default — opt in to run it. A small on-device "
        "model that fixes the wrong-word errors Whisper makes, "
        "as a stage of transcript cleanup — after the rules and "
        "the names dictionary, which always win. English only; "
        "the model downloads once (~3.5 MB) on first use. The "
        "verbatim transcript is never changed.")
    win.tinyfix_check.toggled.connect(win._on_tinyfix_toggled)
    win.tinyfix_check.clicked.connect(win._on_tinyfix_clicked)
    advanced_card.body_layout.addWidget(win.tinyfix_check)

    tinyfix_row = QHBoxLayout()
    tinyfix_row.setSpacing(10)
    tinyfix_label = QLabel("tinyfix mode:")
    tinyfix_label.setObjectName("fieldLabel")
    tinyfix_row.addWidget(tinyfix_label)
    win.tinyfix_mode_combo = QComboBox()
    win.tinyfix_mode_combo.addItem("balanced", "balanced")
    win.tinyfix_mode_combo.addItem("careful", "careful")
    win.tinyfix_mode_combo.setToolTip(
        "Balanced fixes more wrong words; careful makes fewer "
        "wrong changes. Careful is the default.")
    tinyfix_row.addWidget(win.tinyfix_mode_combo)
    tinyfix_row.addStretch(1)
    advanced_card.body_layout.addLayout(tinyfix_row)

    tinyfix_hint = _HintLabel(
        "Careful is the default and only fixes high-confidence "
        "word mix-ups. Balanced fixes more potential mix-ups if a "
        "transcript has frequent homophone errors.")
    tinyfix_hint.setObjectName("hint")
    tinyfix_hint.setWordWrap(True)
    advanced_card.body_layout.addWidget(tinyfix_hint)

    win.settings_disk_label = QLabel("")
    win.settings_disk_label.setObjectName("hint")
    win.settings_disk_label.setWordWrap(True)
    advanced_card.body_layout.addWidget(win.settings_disk_label)

    # Single unified scroll area
    scroll_content = QWidget()
    scroll_layout = QVBoxLayout(scroll_content)
    scroll_layout.setContentsMargins(0, 0, 6, 16)
    scroll_layout.setSpacing(14)
    scroll_layout.addWidget(appearance_card)
    scroll_layout.addWidget(devices_card)
    scroll_layout.addWidget(advanced_card)

    win._settings_form_holder = QWidget()
    holder_layout = QVBoxLayout(win._settings_form_holder)
    holder_layout.setContentsMargins(0, 0, 0, 0)
    holder_layout.setSpacing(0)
    scroll_layout.addWidget(win._settings_form_holder)
    scroll_layout.addStretch(1)

    win._settings_scroll = QScrollArea()
    win._settings_scroll.setWidgetResizable(True)
    win._settings_scroll.setWidget(scroll_content)
    layout.addWidget(win._settings_scroll, 1)

    # Sticky bottom save bar
    bar = QFrame()
    bar.setObjectName("card")
    bar_layout = QHBoxLayout(bar)
    bar_layout.setContentsMargins(16, 10, 16, 10)
    bar_layout.setSpacing(10)
    save_note = QLabel("Unsaved changes apply when you click Save settings.")
    save_note.setObjectName("hint")
    bar_layout.addWidget(save_note, 1)

    win.settings_cancel_btn = QPushButton("Discard changes")
    win.settings_cancel_btn.setMinimumHeight(38)
    win.settings_cancel_btn.setToolTip(
        "Throw away unsaved changes and reload the saved settings.")
    win.settings_cancel_btn.clicked.connect(win._refresh_settings_view)
    bar_layout.addWidget(win.settings_cancel_btn)

    win.settings_save_btn = QPushButton("Save settings")
    win.settings_save_btn.setObjectName("primaryButton")
    win.settings_save_btn.setMinimumHeight(38)
    win.settings_save_btn.setToolTip(
        "Save these settings — output folder, model, diarization, "
        "auto-detect, retention, names dictionary and the rest.")
    win.settings_save_btn.clicked.connect(win._on_settings_save)
    bar_layout.addWidget(win.settings_save_btn)
    layout.addWidget(bar)
    return page
