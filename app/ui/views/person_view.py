"""Person page — modern speaker profile card with side-by-side meetings & utterances."""
from __future__ import annotations

from app.ui.level_meter import QT_AVAILABLE

if QT_AVAILABLE:
    from PyQt6.QtCore import Qt
    from PyQt6.QtWidgets import (
        QFrame,
        QHBoxLayout,
        QLabel,
        QListWidget,
        QPushButton,
        QVBoxLayout,
        QWidget,
    )
    from app.ui.widgets import AvatarBadge, SectionCard


def build_person_view(win) -> QWidget:
    """Build the modernized Person profile page."""
    page = QWidget()
    layout = QVBoxLayout(page)
    layout.setContentsMargins(0, 0, 0, 0)
    layout.setSpacing(14)

    # Profile hero card
    hero_card = QFrame()
    hero_card.setObjectName("card")
    hero_outer = QVBoxLayout(hero_card)
    hero_outer.setContentsMargins(18, 14, 18, 14)
    hero_outer.setSpacing(10)

    hero_row = QHBoxLayout()
    hero_row.setSpacing(14)

    win.person_back_btn = QPushButton("← Back")
    win.person_back_btn.setObjectName("ghostButton")
    win.person_back_btn.setToolTip("Return to the list of known speakers.")
    win.person_back_btn.clicked.connect(win._show_people_list)
    hero_row.addWidget(win.person_back_btn)

    win.person_avatar = AvatarBadge("", size=46)
    hero_row.addWidget(win.person_avatar)

    name_col = QVBoxLayout()
    name_col.setSpacing(2)
    win.person_title_label = QLabel("")
    win.person_title_label.setObjectName("personHeroName")
    name_col.addWidget(win.person_title_label)
    win.person_summary_label = QLabel("")
    win.person_summary_label.setObjectName("hint")
    win.person_summary_label.setWordWrap(True)
    name_col.addWidget(win.person_summary_label)
    hero_row.addLayout(name_col, 1)

    win.person_sample_btn = QPushButton("▶  Play voice sample")
    win.person_sample_btn.setToolTip(
        "Play the speaker's longest turn, so you can hear who they are.")
    win.person_sample_btn.clicked.connect(win._on_person_play_sample)
    hero_row.addWidget(win.person_sample_btn)

    win.person_rename_btn = QPushButton("Rename…")
    win.person_rename_btn.setObjectName("primaryButton")
    win.person_rename_btn.setToolTip(
        "Rename this speaker across every recording.")
    win.person_rename_btn.clicked.connect(win._on_person_rename)
    hero_row.addWidget(win.person_rename_btn)

    hero_outer.addLayout(hero_row)
    win.person_sample_label = QLabel("")
    win.person_sample_label.setObjectName("hint")
    win.person_sample_label.setWordWrap(True)
    hero_outer.addWidget(win.person_sample_label)
    layout.addWidget(hero_card)

    # Side-by-side Meetings & Utterances cards
    split_row = QHBoxLayout()
    split_row.setSpacing(14)

    meetings_card = SectionCard("Meetings")
    win.person_sessions_list = QListWidget()
    win.person_sessions_list.setObjectName("embeddedList")
    win.person_sessions_list.setHorizontalScrollBarPolicy(
        Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
    win.person_sessions_list.setToolTip(
        "Every session this speaker spoke in, newest first. "
        "Click one to load it in the Session view.")
    win.person_sessions_list.setMinimumHeight(160)
    win.person_sessions_list.itemClicked.connect(
        win._on_person_session_clicked)
    meetings_card.body_layout.addWidget(win.person_sessions_list, 1)
    split_row.addWidget(meetings_card, 2)

    utterances_card = SectionCard("Everything they said", subtitle="Click any turn to hear that moment.")
    win.person_utterances_list = QListWidget()
    win.person_utterances_list.setObjectName("embeddedList")
    win.person_utterances_list.setWordWrap(True)
    win.person_utterances_list.setHorizontalScrollBarPolicy(
        Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
    win.person_utterances_list.setToolTip(
        "Every segment this speaker spoke, newest session first. "
        "Click one to hear that moment, where the audio still exists.")
    win.person_utterances_list.itemClicked.connect(
        win._on_person_utterance_clicked)
    utterances_card.body_layout.addWidget(win.person_utterances_list, 1)
    split_row.addWidget(utterances_card, 3)

    layout.addLayout(split_row, 1)
    return page
