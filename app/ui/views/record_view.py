"""Record view — studio capture card on the left, live transcript card on the right."""
from __future__ import annotations

from app.ui.level_meter import QT_AVAILABLE

if QT_AVAILABLE:
    from PyQt6.QtWidgets import (
        QFrame,
        QHBoxLayout,
        QLabel,
        QVBoxLayout,
        QWidget,
    )


def build_record_view(win) -> QWidget:
    """Build the modern Studio Record page from the window's recording widgets."""
    page = QWidget()
    layout = QHBoxLayout(page)
    layout.setContentsMargins(0, 0, 0, 0)
    layout.setSpacing(16)

    # Left: Studio Capture Card
    record_card = QFrame()
    record_card.setObjectName("card")
    record_card.setFixedWidth(384)
    record_layout = QVBoxLayout(record_card)
    record_layout.setContentsMargins(18, 16, 18, 16)
    record_layout.setSpacing(8)

    title_row = QHBoxLayout()
    title_row.setSpacing(8)
    record_title = QLabel("Capture studio")
    record_title.setObjectName("cardTitle")
    title_row.addWidget(record_title)
    title_row.addStretch(1)
    title_row.addWidget(win.auto_badge)
    record_layout.addLayout(title_row)

    record_layout.addWidget(win.mode_label)

    app_picker_row = QHBoxLayout()
    app_picker_row.setSpacing(8)
    app_picker_label = QLabel("App:")
    app_picker_label.setObjectName("fieldLabel")
    app_picker_label.setToolTip(
        "The app whose audio is recorded in “Record one app” mode. "
        "The list refreshes when you open it.")
    app_picker_row.addWidget(app_picker_label)
    app_picker_row.addWidget(win.process_combo, 1)
    app_picker_row.addWidget(win.app_picker_refresh_btn)
    record_layout.addLayout(app_picker_row)
    record_layout.addWidget(win.app_picker_hint_label)
    win.app_picker_label = app_picker_label

    # Studio VU meters section
    div1 = QFrame()
    div1.setObjectName("divider")
    record_layout.addWidget(div1)

    mic_level_label = QLabel("Microphone input")
    mic_level_label.setObjectName("fieldLabel")
    record_layout.addWidget(mic_level_label)
    record_layout.addWidget(win.mic_meter)

    system_level_label = QLabel("System audio")
    system_level_label.setObjectName("fieldLabel")
    record_layout.addWidget(system_level_label)
    record_layout.addWidget(win.system_meter)
    win.system_level_label = system_level_label

    meter_legend = QLabel(
        "Levels — green is optimal, amber is hot, red is clipping.")
    meter_legend.setObjectName("hint")
    meter_legend.setWordWrap(True)
    record_layout.addWidget(meter_legend)

    div2 = QFrame()
    div2.setObjectName("divider")
    record_layout.addWidget(div2)

    # Transport buttons
    record_row = QHBoxLayout()
    record_row.setSpacing(8)
    record_row.addWidget(win.record_btn, 1)
    record_row.addWidget(win.dictation_btn)
    record_layout.addLayout(record_row)
    record_layout.addWidget(win.dictation_note_label)

    transport_row = QHBoxLayout()
    transport_row.setSpacing(8)
    transport_row.addWidget(win.pause_btn, 1)
    transport_row.addWidget(win.resume_btn, 1)
    transport_row.addWidget(win.stop_btn, 1)
    record_layout.addLayout(transport_row)

    bookmark_row = QHBoxLayout()
    bookmark_row.addWidget(win.bookmark_btn, 1)
    record_layout.addLayout(bookmark_row)

    record_layout.addWidget(win.session_label)
    record_layout.addStretch(1)

    left_column = QVBoxLayout()
    left_column.setContentsMargins(0, 0, 0, 0)
    left_column.setSpacing(8)
    left_column.addWidget(record_card)
    left_column.addStretch(1)
    layout.addLayout(left_column)

    # Right: Live Transcript Studio Card
    live_card = QFrame()
    live_card.setObjectName("card")
    live_column = QVBoxLayout(live_card)
    live_column.setContentsMargins(20, 16, 20, 16)
    live_column.setSpacing(10)

    live_header = QHBoxLayout()
    live_title = QLabel("Live transcript")
    live_title.setObjectName("cardTitle")
    live_header.addWidget(live_title)
    live_header.addStretch(1)
    live_column.addLayout(live_header)

    live_hint = QLabel(
        "Draft speech appears here while you record and saves as you go, "
        "so a crash loses at most a few seconds. Final speaker labels run "
        "automatically on Stop.")
    live_hint.setObjectName("hint")
    live_hint.setWordWrap(True)
    live_column.addWidget(live_hint)
    live_column.addWidget(win.live_model_label)

    win.nearlive_list.setObjectName("embeddedList")
    live_column.addWidget(win.nearlive_list, 1)

    div3 = QFrame()
    div3.setObjectName("divider")
    live_column.addWidget(div3)

    live_footer = QHBoxLayout()
    live_footer.setSpacing(10)
    live_footer.addWidget(win.nearlive_label, 1)
    live_footer.addWidget(win.nearlive_btn)
    live_column.addLayout(live_footer)
    live_column.addWidget(win.nearlive_progress)

    layout.addWidget(live_card, 1)
    return page
