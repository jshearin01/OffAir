"""In-app Help / Documentation view (Feature 7, Nov 10 2026).

A view in the main window: a section list on the left, the rendered
docs/ Markdown file for the selected section on the right. The docs/
files are the single source of truth — this view renders them, it
does not duplicate their content — so the in-app help cannot drift
from the repo docs.

Docs path: resolved the same way as every other bundled file, via
:app.func:`app.resources.resource_path` (``docs/`` next to the repo
root in a source checkout, under ``sys._MEIPASS`` in a frozen build —
``docs/`` is in the spec's ``datas``, see ``OffAir.spec`` and
``docs/PACKAGING.md``). A missing file never crashes the app: the
pane shows a plain "not included in this install" message instead.
That matters for frozen installs where docs/ may not be bundled, and
for a future docs deletion — which the test suite also catches
loudly (``tests/test_ui_help.py`` asserts every listed section has
a docs/ source file).

The view needs no Qt at import time for its data: :data:`HELP_SECTIONS`
and :func:`docs_dir` are plain Python, so the section inventory is
unit-testable without PyQt6.
"""
from __future__ import annotations

from pathlib import Path

from app.resources import docs_dir as _bundled_docs_dir

# (section title, docs/ filename) — one section per topic, in the
# order a new user meets the app. The filename is the single source
# of truth for that section's content; every file must exist under
# docs/ (tests/test_ui_help.py enforces this).
HELP_SECTIONS: tuple[tuple[str, str], ...] = (
    ("Getting started", "OVERVIEW.md"),
    ("Recording", "PER_APP_CAPTURE.md"),
    ("Scheduled recordings", "SCHEDULED_RECORDING.md"),
    ("Transcription", "TRANSCRIPTION.md"),
    ("Diarization", "DIARIZATION.md"),
    ("Speakers & renaming", "SPEAKERS.md"),
    ("Search", "SEMANTIC_SEARCH.md"),
    ("Calendar view", "CALENDAR_VIEW.md"),
    ("Outlook linking", "OUTLOOK_LINKING.md"),
    ("Retention", "RETENTION.md"),
    ("Transcript cleanup & names", "TRANSCRIPT_CLEANUP.md"),
    ("Keyboard shortcuts", "KEYBOARD_SHORTCUTS.md"),
    ("MCP server", "MCP.md"),
    ("Privacy", "PRIVACY.md"),
)

#: Shown when a section's docs/ file is missing (frozen install
#: without docs/ bundled, or a file deleted after the section list
#: was written). Plain text, never a crash, never an empty page.
MISSING_DOC_MESSAGE = (
    "This help page is not included in this install.\n\n"
    "The documentation file {filename} could not be found under "
    "{docs_dir}. The full documentation is in the docs/ folder of "
    "the OffAir repository."
)


def docs_dir() -> Path:
    """Absolute path to the bundled docs/ folder (frozen or source).

    Re-exported from :mod:`app.resources` so help-view callers have
    one obvious name for it.
    """
    return _bundled_docs_dir()


def section_source(filename: str, base: Path | None = None) -> Path:
    """Path to one section's docs/ source file."""
    return (base if base is not None else docs_dir()) / filename


def render_section(filename: str, base: Path | None = None) -> str:
    """Markdown text for a section, or the graceful missing-doc message.

    Never raises for a missing/unreadable file — the caller renders
    whatever this returns.
    """
    path = section_source(filename, base)
    try:
        return path.read_text(encoding="utf-8")
    except (OSError, UnicodeDecodeError):
        return MISSING_DOC_MESSAGE.format(
            filename=filename, docs_dir=path.parent)


def create_help_tab(docs_base: Path | None = None):
    """Build the Help view widget (section list + rendered Markdown).

    ``docs_base`` is the test seam: a folder holding the docs/ files
    to render (defaults to the bundled docs/ — see :func:`docs_dir`).
    Raises RuntimeError when PyQt6 is absent, like the other UI
    builders. The returned widget exposes ``section_list`` (the
    QListWidget) and ``doc_browser`` (the QTextBrowser) for tests.
    """
    from PyQt6.QtCore import Qt
    from PyQt6.QtWidgets import (
        QFrame,
        QHBoxLayout,
        QListWidget,
        QSplitter,
        QTextBrowser,
        QVBoxLayout,
        QWidget,
    )

    base = docs_base if docs_base is not None else docs_dir()

    tab = QWidget()
    layout = QHBoxLayout(tab)
    layout.setContentsMargins(0, 0, 0, 0)
    layout.setSpacing(14)

    splitter = QSplitter(Qt.Orientation.Horizontal)
    splitter.setChildrenCollapsible(False)

    nav_card = QFrame()
    nav_card.setObjectName("card")
    nav_layout = QVBoxLayout(nav_card)
    nav_layout.setContentsMargins(10, 10, 10, 10)
    section_list = QListWidget()
    section_list.setObjectName("embeddedList")
    section_list.setMinimumWidth(190)
    section_list.setMaximumWidth(250)
    for title, filename in HELP_SECTIONS:
        section_list.addItem(title)
        section_list.item(section_list.count() - 1).setData(
            Qt.ItemDataRole.UserRole, filename)
    nav_layout.addWidget(section_list)
    splitter.addWidget(nav_card)

    doc_card = QFrame()
    doc_card.setObjectName("card")
    doc_layout = QVBoxLayout(doc_card)
    doc_layout.setContentsMargins(18, 14, 18, 14)
    doc_browser = QTextBrowser()
    doc_browser.setObjectName("helpDocBrowser")
    doc_browser.setFrameShape(QFrame.Shape.NoFrame)
    doc_browser.setStyleSheet("QTextBrowser#helpDocBrowser { background-color: transparent; border: none; padding: 0; }")
    doc_browser.setReadOnly(True)
    doc_browser.setOpenLinks(False)
    doc_layout.addWidget(doc_browser)
    splitter.addWidget(doc_card)
    splitter.setStretchFactor(0, 0)
    splitter.setStretchFactor(1, 1)

    from PyQt6.QtGui import QColor, QPalette, QTextCursor

    current_theme = ["light"]

    def _recolor_links(theme: str) -> None:
        link_hex = "#A5B4FC" if theme == "dark" else "#4F46E5"
        link_color = QColor(link_hex)
        pal = doc_browser.palette()
        pal.setColor(QPalette.ColorRole.Link, link_color)
        pal.setColor(QPalette.ColorRole.LinkVisited, link_color)
        doc_browser.setPalette(pal)
        doc = doc_browser.document()
        cursor = QTextCursor(doc)
        block = doc.begin()
        while block.isValid():
            it = block.begin()
            while not it.atEnd():
                frag = it.fragment()
                if frag.isValid() and frag.charFormat().isAnchor():
                    fmt = frag.charFormat()
                    fmt.setForeground(link_color)
                    cursor.setPosition(frag.position())
                    cursor.setPosition(
                        frag.position() + frag.length(),
                        QTextCursor.MoveMode.KeepAnchor,
                    )
                    cursor.mergeCharFormat(fmt)
                it += 1
            block = block.next()

    def _apply_theme(theme: str) -> None:
        current_theme[0] = theme
        if theme == "dark":
            css = (
                "a { color: #A5B4FC; text-decoration: underline; } "
                "code { background-color: #2A2A32; color: #E4E4E7; }"
            )
        else:
            css = (
                "a { color: #4F46E5; text-decoration: underline; } "
                "code { background-color: #F1EFEA; color: #1C1917; }"
            )
        doc_browser.document().setDefaultStyleSheet(css)
        row = section_list.currentRow()
        if row >= 0:
            _show_section(row)
        else:
            _recolor_links(theme)

    def _show_section(row: int) -> None:
        item = section_list.item(row)
        if item is None:
            return
        filename = item.data(Qt.ItemDataRole.UserRole)
        doc_browser.setMarkdown(render_section(filename, base))
        _recolor_links(current_theme[0])

    section_list.currentRowChanged.connect(_show_section)
    _apply_theme("light")
    # Select the first section so the tab is never an empty pane.
    section_list.setCurrentRow(0)

    layout.addWidget(splitter)
    tab.section_list = section_list  # type: ignore[attr-defined]
    tab.doc_browser = doc_browser  # type: ignore[attr-defined]
    tab.docs_base = base  # type: ignore[attr-defined]
    tab.set_theme = _apply_theme  # type: ignore[attr-defined]
    return tab
