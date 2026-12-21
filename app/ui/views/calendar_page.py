"""Calendar view — modern elevated calendar card."""
from __future__ import annotations

from app.ui.level_meter import QT_AVAILABLE

if QT_AVAILABLE:
    from PyQt6.QtWidgets import QFrame, QVBoxLayout, QWidget

from app.ui.calendar_view import CalendarWidget


def build_calendar_view(win) -> QWidget:
    """Build the modernized Calendar page inside an elevated card."""
    page = QWidget()
    layout = QVBoxLayout(page)
    layout.setContentsMargins(0, 0, 0, 0)
    layout.setSpacing(12)

    card = QFrame()
    card.setObjectName("card")
    card_layout = QVBoxLayout(card)
    card_layout.setContentsMargins(16, 14, 16, 14)
    card_layout.setSpacing(10)

    win.calendar_widget = CalendarWidget(win.config.output_root)
    win.calendar_widget.session_requested.connect(
        win._on_calendar_open_session)
    win.calendar_speaker_combo = win.calendar_widget.speaker_combo
    win.calendar_speaker_combo.currentIndexChanged.connect(
        win._on_calendar_speaker_changed)
    _original_refresh = win.calendar_widget.refresh

    def _refresh_with_filter() -> None:
        _original_refresh()
        win._apply_calendar_speaker_filter()

    win.calendar_widget.refresh = _refresh_with_filter
    card_layout.addWidget(win.calendar_widget, 1)
    layout.addWidget(card, 1)
    return page
