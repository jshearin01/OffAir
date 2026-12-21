"""Schedules view — elevated upcoming schedules card + creation form card."""
from __future__ import annotations

from app.ui.level_meter import QT_AVAILABLE

if QT_AVAILABLE:
    from PyQt6.QtWidgets import (
        QFormLayout,
        QFrame,
        QHBoxLayout,
        QVBoxLayout,
        QWidget,
    )
    from app.ui.widgets import ScheduleRowDelegate, SectionCard


def build_schedules_view(win) -> QWidget:
    """Build the modernized Schedules page."""
    page = QWidget()
    layout = QVBoxLayout(page)
    layout.setContentsMargins(0, 0, 0, 0)
    layout.setSpacing(14)

    # Top card: Scheduled recordings list + actions
    list_card = SectionCard(
        "Upcoming & recent schedules",
        subtitle=(
            "One-off timers that start recording automatically while OffAir "
            "is running. Schedules created by a connected AI agent appear here too."
        ),
    )
    win.schedule_list.setObjectName("embeddedList")
    win.schedule_list.setMouseTracking(True)
    win.schedule_list.setItemDelegate(ScheduleRowDelegate(win.schedule_list))
    list_card.body_layout.addWidget(win.schedule_list, 1)

    div = QFrame()
    div.setObjectName("divider")
    list_card.body_layout.addWidget(div)

    list_actions_row = QHBoxLayout()
    list_actions_row.setSpacing(8)
    list_actions_row.addWidget(win.schedule_selection_hint_label, 1)
    list_actions_row.addWidget(win.schedule_cancel_btn)
    list_actions_row.addWidget(win.schedule_delete_btn)
    list_card.body_layout.addLayout(list_actions_row)
    layout.addWidget(list_card, 1)

    # Bottom card: Schedule creation form
    form_card = SectionCard("Schedule a recording")
    form = QFormLayout()
    form.setContentsMargins(0, 0, 0, 0)
    form.setSpacing(10)
    form.addRow("When (date and time):", win.schedule_datetime)
    form.addRow("App:", win.schedule_app_combo)
    form.addRow("Subject:", win.schedule_subject_edit)
    form_card.body_layout.addLayout(form)

    buttons_row = QHBoxLayout()
    buttons_row.setSpacing(10)
    win.schedule_add_btn.setObjectName("primaryButton")
    buttons_row.addWidget(win.schedule_add_btn)
    buttons_row.addWidget(win.schedule_hint_label, 1)
    form_card.body_layout.addLayout(buttons_row)
    layout.addWidget(form_card)
    return page
