"""People view — elevated known speakers card with circular monogram avatars."""
from __future__ import annotations

from app.ui.level_meter import QT_AVAILABLE

if QT_AVAILABLE:
    from PyQt6.QtWidgets import (
        QFrame,
        QHBoxLayout,
        QPushButton,
        QStackedWidget,
        QVBoxLayout,
        QWidget,
    )
    from app.ui.widgets import PeopleRowDelegate, SectionCard

from app.ui.views.person_view import build_person_view


def build_people_view(win) -> QWidget:
    """Build the modernized People page (list + person detail stack)."""
    page = QWidget()
    layout = QVBoxLayout(page)
    layout.setContentsMargins(0, 0, 0, 0)
    layout.setSpacing(12)

    list_page = QWidget()
    list_layout = QVBoxLayout(list_page)
    list_layout.setContentsMargins(0, 0, 0, 0)
    list_layout.setSpacing(12)

    card = SectionCard(
        "Known speakers",
        subtitle=(
            "Voices learned across your calls. Select a person to Play sample "
            "to hear their voice, Rename them across every recording, or Open "
            "person page to browse everything they said."
        ),
    )
    win.known_speakers_list.setObjectName("embeddedList")
    win.known_speakers_list.setMouseTracking(True)
    win.known_speakers_list.setItemDelegate(
        PeopleRowDelegate(win.known_speakers_list))
    card.body_layout.addWidget(win.known_speakers_list, 1)

    div = QFrame()
    div.setObjectName("divider")
    card.body_layout.addWidget(div)

    known_row = QHBoxLayout()
    known_row.setSpacing(8)
    known_row.addWidget(win.play_known_btn)
    known_row.addWidget(win.rename_known_btn)
    known_row.addStretch(1)
    win.open_person_btn = QPushButton("Open person page")
    win.open_person_btn.setObjectName("primaryButton")
    win.open_person_btn.setToolTip(
        "Open this speaker's page — every meeting with them, "
        "everything they said, and their voice sample.")
    win.open_person_btn.clicked.connect(win._on_open_person_page)
    known_row.addWidget(win.open_person_btn)
    card.body_layout.addLayout(known_row)
    list_layout.addWidget(card, 1)

    stack = QStackedWidget()
    stack.addWidget(list_page)
    stack.addWidget(build_person_view(win))
    win.people_stack = stack
    layout.addWidget(stack)
    return page
