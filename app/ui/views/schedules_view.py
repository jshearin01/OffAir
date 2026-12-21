"""Schedules view — one-off scheduled recordings, on their own page.

Moved here from the compact card under the Record card (Dec 2026):
schedules get the full page width now — the list, the add form and
the consent note, with room to read them. Nothing about behaviour
moved with the layout: the widgets are the window's (created in
``MainWindow``), the 2 s firing timer still lives on the window,
and the MCP scheduling tools share the same store file, so a
schedule created by an agent appears here without a restart and
one created here is visible to the tools. Statuses are the
store's: pending, fired, skipped, expired, cancelled — pending
first, then the last week's history (see
``app.storage.schedules.visible_schedules``).
"""
from __future__ import annotations

from app.ui.level_meter import QT_AVAILABLE

if QT_AVAILABLE:
    from PyQt6.QtWidgets import (
        QFormLayout,
        QFrame,
        QHBoxLayout,
        QLabel,
        QVBoxLayout,
        QWidget,
    )


def build_schedules_view(win) -> QWidget:
    """Build the Schedules page from the window's schedule widgets."""
    page = QWidget()
    layout = QVBoxLayout(page)
    layout.setContentsMargins(0, 0, 0, 0)
    layout.setSpacing(12)

    title = QLabel("Schedules")
    title.setObjectName("sectionTitle")
    layout.addWidget(title)
    hint = QLabel(
        "One-off timers that start a recording at a set time, "
        "while OffAir is running. A due schedule fires even if "
        "you are on another page; one whose time passed while "
        "the app was closed expires instead of firing late. "
        "Schedules can also be created by an AI agent connected "
        "to OffAir — those appear here too.")
    hint.setObjectName("hint")
    hint.setWordWrap(True)
    layout.addWidget(hint)

    # The list fills the page: pending first, then recent history.
    # "No recordings scheduled" is the empty state (see
    # MainWindow._refresh_schedule_list).
    layout.addWidget(win.schedule_list, 1)
    list_actions_row = QHBoxLayout()
    list_actions_row.setSpacing(8)
    list_actions_row.addWidget(win.schedule_selection_hint_label, 1)
    list_actions_row.addWidget(win.schedule_cancel_btn)
    list_actions_row.addWidget(win.schedule_delete_btn)
    layout.addLayout(list_actions_row)

    # The add form: one card, labelled rows, the same widgets the
    # Record-view card used — only the layout is new.
    form_card = QFrame()
    form_card.setObjectName("card")
    form_layout = QVBoxLayout(form_card)
    form_layout.setContentsMargins(16, 12, 16, 12)
    form_layout.setSpacing(8)
    form_title = QLabel("Schedule a recording")
    form_title.setObjectName("sectionTitle")
    form_layout.addWidget(form_title)
    form = QFormLayout()
    form.setContentsMargins(0, 0, 0, 0)
    form.setSpacing(8)
    form.addRow("When (date and time):", win.schedule_datetime)
    form.addRow("App:", win.schedule_app_combo)
    form.addRow("Subject:", win.schedule_subject_edit)
    form_layout.addLayout(form)
    buttons_row = QHBoxLayout()
    buttons_row.setSpacing(8)
    win.schedule_add_btn.setObjectName("primaryButton")
    buttons_row.addWidget(win.schedule_add_btn)
    buttons_row.addStretch(1)
    form_layout.addLayout(buttons_row)
    form_layout.addWidget(win.schedule_hint_label)
    layout.addWidget(form_card)
    return page
